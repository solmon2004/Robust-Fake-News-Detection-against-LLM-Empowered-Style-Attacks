import torch

from fakenews.models.losses import (
    combined_robust_loss,
    label_smoothed_ce,
    masked_attribution_bce,
    symmetric_jsd_loss,
)


def test_symmetric_jsd_is_zero_for_identical_and_symmetric() -> None:
    a = torch.tensor([[2.0, -1.0], [-0.5, 1.5]])
    b = torch.tensor([[-1.0, 2.0], [0.2, 0.4]])
    assert torch.allclose(symmetric_jsd_loss(a, a), torch.tensor(0.0), atol=1e-6)
    ab = symmetric_jsd_loss(a, b)
    ba = symmetric_jsd_loss(b, a)
    assert ab > 0.0
    assert torch.allclose(ab, ba, atol=1e-6)


def test_masked_attribution_bce_excludes_real_articles_from_loss_and_grad() -> None:
    logits = torch.zeros((2, 4), requires_grad=True)
    # Row 0 is real (label=0, targets all zero); row 1 is fake (label=1, mixed targets).
    targets = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]])
    veracity = torch.tensor([0, 1])

    loss_masked = masked_attribution_bce(logits, targets, veracity, fake_only_mask=True)
    loss_masked.backward()
    assert logits.grad is not None
    assert torch.allclose(logits.grad[0], torch.zeros(4))
    assert not torch.allclose(logits.grad[1], torch.zeros(4))

    # When batch has only real articles, masked loss is 0.0.
    real_only = torch.zeros((2, 4), requires_grad=True)
    zero_loss = masked_attribution_bce(
        real_only, torch.zeros((2, 4)), torch.tensor([0, 0]), fake_only_mask=True
    )
    assert zero_loss.item() == 0.0


def test_combined_robust_loss_uses_worst_view_and_supports_attr_ablation() -> None:
    orig_logits = torch.tensor([[3.0, -3.0], [-3.0, 3.0]])
    # View 0 easy, View 1 hard (wrong) for both rows.
    view_easy = torch.tensor([[2.5, -2.5], [-2.5, 2.5]])
    view_hard = torch.tensor([[-2.0, 2.0], [2.0, -2.0]])
    view_logits = torch.stack([view_easy, view_hard], dim=1)  # (B, V, 2)
    labels = torch.tensor([0, 1])

    attr_logits = torch.full((2, 4), 4.0)
    attr_targets = torch.zeros((2, 4))

    with_attr = combined_robust_loss(
        orig_logits=orig_logits,
        view_logits=view_logits,
        labels=labels,
        attr_logits=attr_logits,
        attr_targets=attr_targets,
        worst_weight=1.0,
        jsd_weight=0.5,
        attr_weight=1.0,
        fake_only_mask=True,
    )
    without_attr = combined_robust_loss(
        orig_logits=orig_logits,
        view_logits=view_logits,
        labels=labels,
        attr_logits=attr_logits,
        attr_targets=attr_targets,
        worst_weight=1.0,
        jsd_weight=0.5,
        attr_weight=0.0,
        fake_only_mask=True,
    )
    assert with_attr.item() > without_attr.item()

    # Worst-view loss must exceed easy-view loss alone.
    expected_base = label_smoothed_ce(orig_logits, labels, smoothing=0.05)
    expected_hard = label_smoothed_ce(view_hard, labels, smoothing=0.05)
    assert without_attr.item() >= (expected_base + expected_hard).item() - 1e-6


def test_jsd_is_finite_for_extreme_fp16_logits_and_masked_bce_backward_works() -> None:
    a = torch.tensor([[50.0, -50.0], [-40.0, 40.0]], dtype=torch.float16, requires_grad=True)
    b = torch.tensor([[-50.0, 50.0], [-40.0, 40.0]], dtype=torch.float16, requires_grad=True)
    jsd = symmetric_jsd_loss(a, b)
    assert torch.isfinite(jsd)
    jsd.backward()
    assert a.grad is not None and torch.isfinite(a.grad).all()
    assert b.grad is not None and torch.isfinite(b.grad).all()

    real_only = torch.zeros((2, 4), requires_grad=True)
    zero_loss = masked_attribution_bce(
        real_only, torch.zeros((2, 4)), torch.tensor([0, 0]), fake_only_mask=True
    )
    assert isinstance(zero_loss, torch.Tensor)
    assert zero_loss.requires_grad
    zero_loss.backward()
    assert real_only.grad is not None
    assert torch.allclose(real_only.grad, torch.zeros_like(real_only))
