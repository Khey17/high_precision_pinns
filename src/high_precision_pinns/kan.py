from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SplineKANLayer(nn.Module):
    """Sum per-edge SiLU terms and cubic splines on a fixed four-interval grid."""

    def __init__(self, input_features: int, output_features: int) -> None:
        super().__init__()
        # Four intervals on [-1, 1], with the seven cubic basis centers.
        centers = torch.linspace(-1.5, 1.5, steps=7)
        self.register_buffer("centers", centers, persistent=False)
        self.base_weight = nn.Parameter(torch.empty(output_features, input_features))
        self.spline_weight = nn.Parameter(
            torch.empty(output_features, input_features, centers.numel())
        )
        nn.init.xavier_uniform_(self.base_weight)
        nn.init.normal_(self.spline_weight, std=0.1 / math.sqrt(input_features))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # The uniform cubic B-spline has support two grid spacings on each side.
        offset = (2.0 * (inputs.unsqueeze(-1) - self.centers)).clamp(-2.0, 2.0)
        distance = offset.abs()
        center_piece = 4.0 - 6.0 * offset.square() + 3.0 * distance.pow(3)
        outer_piece = (2.0 - distance).pow(3)
        basis = torch.where(distance < 1.0, center_piece, outer_piece) / 6.0

        base = F.linear(F.silu(inputs), self.base_weight)
        spline = F.linear(basis.flatten(start_dim=-2), self.spline_weight.flatten(start_dim=1))
        return base + spline


class SplineKAN(nn.Module):
    """Fixed-grid KAN for a scalar input on the Burgers computational domain."""

    def __init__(self, width: int, depth: int, z_max: float) -> None:
        super().__init__()
        if not math.isfinite(z_max) or z_max <= 0.0:
            raise ValueError("KAN needs a positive finite z_max")
        self.z_max = z_max
        sizes = [1] + [width] * (depth - 1) + [1]
        self.network = nn.Sequential(
            *(SplineKANLayer(inputs, outputs) for inputs, outputs in zip(sizes[:-1], sizes[1:]))
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.network(z / self.z_max)
