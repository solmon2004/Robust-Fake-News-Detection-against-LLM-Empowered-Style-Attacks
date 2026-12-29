import pytest
import torch

from fakenews.models.grl import GradientReversalLayer, grl_lambda_schedule


def test_grl_is_identity_forward_and_reverses_scaled_gradient() -> None:
    x = torch.tensor([[1.0, -2.0, 3.5]], requires_grad=True)
    layer = GradientReversalLayer(lambda_=0.4)
    y = layer(x)
    assert torch.allclose(y, x)

    loss = (y * torch.tensor([[2.0, 5.0, -1.0]])).sum()
    loss.backward()
    assert x.grad is not None
    expected = -0.4 * torch.tensor([[2.0, 5.0, -1.0]])
    assert torch.allclose(x.grad, expected)


def test_grl_zeros_gradient_when_lambda_is_zero() -> None:
    x = torch.tensor([[2.0, -3.0]], requires_grad=True)
    layer = GradientReversalLayer(lambda_=0.0)
    layer(x).sum().backward()
    assert x.grad is not None
    assert torch.allclose(x.grad, torch.zeros_like(x))


def test_grl_lambda_schedule_ramps_monotonically_from_zero_to_near_one() -> None:
    p0 = grl_lambda_schedule(0.0)
    pm = grl_lambda_schedule(0.5)
    p1 = grl_lambda_schedule(1.0)
    assert p0 == pytest.approx(0.0, abs=1e-6)
    assert p0 < pm < p1
    assert p1 > 0.98
    with pytest.raises(ValueError, match="progress"):
        grl_lambda_schedule(1.5)
