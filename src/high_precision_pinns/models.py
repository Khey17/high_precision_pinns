from __future__ import annotations

import math

import torch
from torch import nn

from .kan import SplineKAN


class MLP(nn.Module):
    """Paper MLP: ``depth`` counts all linear layers, including output."""

    def __init__(self, width: int = 20, depth: int = 4, *, input_features: int = 1) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be at least 2")
        layers: list[nn.Module] = [nn.Linear(input_features, width), nn.Tanh()]
        for _ in range(2, depth):
            layers.extend((nn.Linear(width, width), nn.Tanh()))
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.network(z)


class FourierFeatures(nn.Module):
    """Give the MLP the original coordinate and two fixed frequency pairs."""

    def __init__(self, z_max: float) -> None:
        super().__init__()
        if not math.isfinite(z_max) or z_max <= 0.0:
            raise ValueError("Fourier features need a positive finite z_max")
        self.angular_scale = math.tau / z_max
        self.register_buffer("cycles", torch.tensor([1, 4]), persistent=False)

    @property
    def output_features(self) -> int:
        return 1 + 2 * self.cycles.numel()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        phase = (self.angular_scale * z) * self.cycles
        return torch.cat((z, phase.sin(), phase.cos()), dim=-1)


class BurgersAnsatz(nn.Module):
    """Hard-constrained representation of the Burgers similarity profile.

    Training uses both signs inside the parity projection, but samples only the
    positive half-domain because the final profile is odd.
    """

    def __init__(
        self,
        lambda_value: float,
        asymptotics: str,
        width: int = 20,
        depth: int = 4,
        cutoff_power: int = 15,
        *,
        architecture: str = "mlp",
        z_max: float = 30.0,
    ) -> None:
        super().__init__()
        if asymptotics not in {"weak", "exact"}:
            raise ValueError("asymptotics must be 'weak' or 'exact'")
        self.lambda_value = float(lambda_value)
        self.asymptotics = asymptotics
        self.cutoff_power = int(cutoff_power)
        if architecture == "mlp":
            self.core = MLP(width=width, depth=depth)
        elif architecture == "fourier":
            features = FourierFeatures(z_max)
            self.core = nn.Sequential(
                features, MLP(width, depth, input_features=features.output_features)
            )
        elif architecture == "kan":
            self.core = SplineKAN(width=width, depth=depth, z_max=z_max)
        else:
            raise ValueError("architecture must be 'mlp', 'fourier', or 'kan'")

    @property
    def origin_power(self) -> float:
        return 1.0 + 1.0 / self.lambda_value

    @property
    def far_field_power(self) -> float:
        return self.lambda_value / (1.0 + self.lambda_value)

    def odd_core(self, z: torch.Tensor) -> torch.Tensor:
        raw_difference = self.core(z) - self.core(-z)
        # This matches the scaling choices in the released notebooks.
        return raw_difference if self.asymptotics == "exact" else 0.5 * raw_difference

    def network_part(self, z: torch.Tensor) -> torch.Tensor:
        if self.asymptotics == "exact":
            return self.odd_core(z)
        return z.pow(4) * self.odd_core(z)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.asymptotics == "weak":
            origin_term = torch.sign(z) * torch.abs(z).pow(self.origin_power)
            return -z + origin_term + self.network_part(z)

        y = torch.sinh(z)
        abs_y = torch.abs(y)
        # Clamp only the fractional far-field factor. This avoids its infinite
        # derivative at exactly y=0, while keeping the ratio form of the cutoff
        # numerically stable when y is around 1e12.
        safe_abs_y = abs_y.clamp_min(1e-30)
        cutoff = (abs_y / (1.0 + abs_y)).pow(self.cutoff_power)
        cutoff_far_field = -torch.sign(y) * cutoff * safe_abs_y.pow(self.far_field_power)
        return self.network_part(z) + cutoff_far_field
