"""Independent float64 autograd reference for the Triangle Splatting+ rasterizer.

Transcribes the forward pass of forward.cu (window normalized at the incenter, screen-space
barycentric color, front-to-back compositing) in plain PyTorch. No gradient is hand-written, so
it can judge the CUDA backward. O(triangles x pixels): small scenes only.
"""
import torch


def render(verts, faces, weights, colors, full_proj, W, H, sigma,
           detach_norm=False, detach_interior=False, detach_window=False, bg=None, with_alpha=False,
           clamp_grad=True):
    """Returns (3, H, W), black background unless bg is given; with_alpha adds (H, W) coverage.

    full_proj is the transposed matrix TS+ passes. clamp_grad=False passes gradients straight
    through the 0.99 alpha cap, which is what the CUDA backward does."""
    hom = torch.cat([verts, torch.ones_like(verts[:, :1])], 1) @ full_proj
    ndc = hom[:, :2] / (hom[:, 3:4] + 1e-7)
    size = torch.tensor([W, H], dtype=verts.dtype, device=verts.device)
    p = ((ndc + 1) * size - 1) * 0.5
    order = hom[faces, 3].mean(1).argsort()
    ys, xs = torch.meshgrid(torch.arange(H, device=verts.device), torch.arange(W, device=verts.device),
                            indexing="ij")
    pix = torch.stack([xs, ys], -1).reshape(-1, 2).to(verts.dtype)
    T = torch.ones(pix.shape[0], dtype=verts.dtype, device=verts.device)
    C = torch.zeros(pix.shape[0], 3, dtype=verts.dtype, device=verts.device)
    for f in order.tolist():
        tri = p[faces[f]]
        q = tri.detach() if detach_window else tri
        nxt = q.roll(-1, 0)
        n = torch.stack([nxt[:, 1] - q[:, 1], q[:, 0] - nxt[:, 0]], 1)
        n = n / n.norm(dim=1, keepdim=True)
        off = -(n * q).sum(1)
        side = torch.stack([(q[1] - q[2]).norm(), (q[0] - q[2]).norm(), (q[0] - q[1]).norm()])
        inc = (side[:, None] * q).sum(0) / side.sum()
        s = torch.where((n @ inc + off) > 0, -1.0, 1.0).to(verts.dtype)
        n, off = n * s[:, None], off * s
        center = (n @ inc + off)[0]
        center = center.detach() if detach_norm else center
        d = pix @ n.T + off
        inside = (d <= 0).all(1)
        phi = (d.max(1).values / center).clamp(min=1e-30)
        a = weights[faces[f]].min() * phi ** sigma
        capped = torch.clamp(a, max=0.99)
        a = capped if clamp_grad else a + (capped - a).detach()
        a = torch.where(inside & (a >= 1 / 255), a, torch.zeros_like(a))
        u = tri.detach() if detach_interior else tri
        e0, e1, e2 = u[1] - u[0], u[2] - u[0], pix - u[0]
        den = e0[0] * e1[1] - e1[0] * e0[1]
        b1 = (e2[:, 0] * e1[1] - e1[0] * e2[:, 1]) / den
        b2 = (e0[0] * e2[:, 1] - e2[:, 0] * e0[1]) / den
        c = colors[faces[f]]
        col = (1 - b1 - b2)[:, None] * c[0] + b1[:, None] * c[1] + b2[:, None] * c[2]
        live = T * (1 - a) >= 1e-4
        a = torch.where(live, a, torch.zeros_like(a))
        C = C + (a * T)[:, None] * col
        T = T * (1 - a)
    if bg is not None:
        C = C + T[:, None] * bg
    img = C.T.reshape(3, H, W)
    return (img, (1 - T).reshape(H, W)) if with_alpha else img


def sh_colors(verts, shs, degree, campos):
    """Per-vertex RGB from real spherical harmonics, (V, 16, 3), written from the standard basis."""
    x, y, z = torch.nn.functional.normalize(verts - campos, dim=1).unbind(1)
    xx, yy, zz = x * x, y * y, z * z
    basis = [torch.full_like(x, 0.28209479177387814)]
    if degree > 0:
        basis += [-0.4886025119029199 * y, 0.4886025119029199 * z, -0.4886025119029199 * x]
    if degree > 1:
        basis += [1.0925484305920792 * x * y, -1.0925484305920792 * y * z,
                  0.31539156525252005 * (2 * zz - xx - yy), -1.0925484305920792 * x * z,
                  0.5462742152960396 * (xx - yy)]
    if degree > 2:
        basis += [-0.5900435899266435 * y * (3 * xx - yy), 2.890611442640554 * x * y * z,
                  -0.4570457994644658 * y * (4 * zz - xx - yy),
                  0.3731763325901154 * z * (2 * zz - 3 * xx - 3 * yy),
                  -0.4570457994644658 * x * (4 * zz - xx - yy), 1.445305721320277 * z * (xx - yy),
                  -0.5900435899266435 * x * (xx - 3 * yy)]
    b = torch.stack(basis, 1)
    return ((b[:, :, None] * shs[:, :b.shape[1]]).sum(1) + 0.5).clamp(min=0)
