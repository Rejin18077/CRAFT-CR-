import pytest
import torch
import torch.nn.functional as F
from craft_cr.attention import triangular_attention


def reference(q, k, v, upper):
    q, k = F.elu(q) + 1, F.elu(k) + 1
    out = []
    for i in range(q.shape[2]):
        sl = slice(i, None) if upper else slice(None, i + 1)
        weights = torch.einsum('bhd,bhnd->bhn', q[:, :, i], k[:, :, sl])
        out.append(torch.einsum('bhn,bhne->bhe', weights, v[:, :, sl]) /
                   (weights.sum(-1, keepdim=True) + 1e-6))
    return torch.stack(out, dim=2)


@pytest.mark.parametrize('upper', [False, True])
def test_reference_and_gradients(upper):
    torch.manual_seed(4)
    q, k, v = [torch.randn(1, 2, 8, 3, dtype=torch.double, requires_grad=True) for _ in range(3)]
    actual = triangular_attention(q, k, v, upper=upper, chunk_size=3)
    expected = reference(q, k, v, upper)
    torch.testing.assert_close(actual, expected)
    grad_a = torch.autograd.grad(actual.square().sum(), (q, k, v), retain_graph=True)
    grad_b = torch.autograd.grad(expected.square().sum(), (q, k, v))
    for a, b in zip(grad_a, grad_b):
        torch.testing.assert_close(a, b)


def test_all_invalid_is_zero():
    x = torch.randn(1, 2, 4, 3)
    out = triangular_attention(x, x, x, valid=torch.zeros(1, 4, dtype=torch.bool))
    assert torch.isfinite(out).all() and not out.any()
