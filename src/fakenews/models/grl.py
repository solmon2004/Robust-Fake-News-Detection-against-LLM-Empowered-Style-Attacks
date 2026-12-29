"""Gradient Reversal Layer (GRL) and standard domain-adaptation ramp schedule."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn


def grl_lambda_schedule(progress: float, gamma: float = 10.0) -> float:
    """Ramp GRL reversal factor smoothly from 0.0 to ~1.0 over training progress [0, 1]."""
    if not 0.0 <= progress <= 1.0:
        raise ValueError(f"progress must be in [0, 1], got {progress}")
    return (2.0 / (1.0 + math.exp(-gamma * progress))) - 1.0


class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, lambda_: float) -> Tensor:
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, None]:
        grad_out = grad_outputs[0]
        scale = float(ctx.lambda_)
        return -scale * grad_out, None


class GradientReversalLayer(nn.Module):
    """Identity forward pass; negates and scales upstream gradients by lambda_."""

    def __init__(self, lambda_: float = 1.0) -> None:
        super().__init__()
        self.lambda_ = float(lambda_)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = _GradientReversalFn.apply(x, self.lambda_)
        return out
