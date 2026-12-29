"""Style-invariant losses: label-smoothed CE, worst-view CE, JSD, and masked attr BCE."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def label_smoothed_ce(logits: Tensor, targets: Tensor, smoothing: float = 0.05) -> Tensor:
    """Mean label-smoothed cross-entropy over a batch."""
    return F.cross_entropy(logits, targets, label_smoothing=smoothing)


def symmetric_jsd_loss(logits_a: Tensor, logits_b: Tensor) -> Tensor:
    """Bounded, symmetric JSD computed in float32 log-space for fp16 AMP stability."""
    log_p = F.log_softmax(logits_a.float(), dim=-1)
    log_q = F.log_softmax(logits_b.float(), dim=-1)
    p = log_p.exp()
    q = log_q.exp()
    log_m = torch.log(torch.clamp(0.5 * (p + q), min=1e-12))
    kl_pm = torch.sum(p * (log_p - log_m), dim=-1).mean()
    kl_qm = torch.sum(q * (log_q - log_m), dim=-1).mean()
    return 0.5 * (kl_pm + kl_qm)


def masked_attribution_bce(
    attr_logits: Tensor,
    attr_targets: Tensor,
    veracity_labels: Tensor,
    *,
    fake_only_mask: bool = True,
) -> Tensor:
    """Multi-label BCE optionally masked to fake rows (since real_attr_nonzero == 0)."""
    per_elem = F.binary_cross_entropy_with_logits(attr_logits, attr_targets, reduction="none")
    per_row = per_elem.mean(dim=-1)
    if not fake_only_mask:
        return per_row.mean()
    mask = (veracity_labels == 1).to(dtype=attr_logits.dtype)
    denom = mask.sum()
    if denom.item() == 0.0:
        return attr_logits.sum() * 0.0
    return (per_row * mask).sum() / denom


def worst_view_ce(view_logits: Tensor, targets: Tensor, smoothing: float = 0.05) -> Tensor:
    """Compute mean CE on the single hardest (highest-loss) rewrite view per article."""
    bsz, n_views, n_classes = view_logits.shape
    flat_logits = view_logits.reshape(bsz * n_views, n_classes)
    flat_targets = targets.unsqueeze(1).expand(bsz, n_views).reshape(bsz * n_views)
    per_view = F.cross_entropy(
        flat_logits, flat_targets, label_smoothing=smoothing, reduction="none"
    ).reshape(bsz, n_views)
    return per_view.max(dim=1).values.mean()


def combined_robust_loss(
    *,
    orig_logits: Tensor,
    view_logits: Tensor | None,
    labels: Tensor,
    smoothing: float = 0.05,
    worst_weight: float = 1.0,
    jsd_weight: float = 0.5,
    attr_logits: Tensor | None = None,
    attr_targets: Tensor | None = None,
    attr_weight: float = 0.0,
    fake_only_mask: bool = True,
    style_logits: Tensor | None = None,
    style_targets: Tensor | None = None,
    style_weight: float = 0.0,
) -> Tensor:
    """Combine veracity, worst-view, JSD consistency, masked attribution, and GRL style terms."""
    total = label_smoothed_ce(orig_logits, labels, smoothing=smoothing)

    if view_logits is not None and (worst_weight > 0.0 or jsd_weight > 0.0):
        if worst_weight > 0.0:
            total = total + worst_weight * worst_view_ce(view_logits, labels, smoothing=smoothing)
        if jsd_weight > 0.0:
            mean_view_logits = view_logits.mean(dim=1)
            total = total + jsd_weight * symmetric_jsd_loss(orig_logits, mean_view_logits)

    if attr_weight > 0.0 and attr_logits is not None and attr_targets is not None:
        total = total + attr_weight * masked_attribution_bce(
            attr_logits, attr_targets, labels, fake_only_mask=fake_only_mask
        )

    if style_weight > 0.0 and style_logits is not None and style_targets is not None:
        total = total + style_weight * F.cross_entropy(style_logits, style_targets)

    return total
