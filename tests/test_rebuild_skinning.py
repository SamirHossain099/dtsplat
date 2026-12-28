import torch

from dts.deform import ControlNodeDeformer


def test_sliced_skinning_matches_full_table():
    torch.manual_seed(0)
    v = torch.rand(250_001, 3)
    d = ControlNodeDeformer(v, num_nodes=64, knn=8, learn_skinning=True)
    d2, idx = torch.cdist(v, d.nodes).pow(2).topk(8, dim=1, largest=False)
    w = torch.exp(-d2 / d2[:, -1].mean())
    assert torch.equal(d.skin_idx, idx)
    assert torch.allclose(d.skin_w, w / w.sum(1, keepdim=True), atol=1e-6)
