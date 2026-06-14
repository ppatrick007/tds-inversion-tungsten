import torch

from okmc_reverse.inference.embedding import CurveEmbedding


def test_embedding_shape():
    net = CurveEmbedding(n_in=58, out_dim=16)
    y = net(torch.randn(7, 58))
    assert y.shape == (7, 16) and torch.isfinite(y).all()
