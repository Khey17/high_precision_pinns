from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import brentq

from .config import ExperimentConfig
from .models import BurgersAnsatz


def derivative(value: torch.Tensor, variable: torch.Tensor, *, create_graph: bool = True) -> torch.Tensor:
    return torch.autograd.grad(
        value,
        variable,
        grad_outputs=torch.ones_like(value),
        create_graph=create_graph,
        retain_graph=True,
    )[0]


def burgers_residual(
    model: BurgersAnsatz,
    z: torch.Tensor,
    lambda_value: float,
    *,
    create_graph: bool = True,
) -> torch.Tensor:
    """Profile-equation residual, evaluated stably in the compact z variable."""

    profile = model(z)
    profile_z = derivative(profile, z, create_graph=True)
    transport = ((1.0 + lambda_value) * torch.sinh(z) + profile) / torch.cosh(z)
    residual = -lambda_value * profile + transport * profile_z
    if not create_graph:
        return residual.detach()
    return residual


@dataclass
class LossComponents:
    total: torch.Tensor
    interior: torch.Tensor
    smoothness: torch.Tensor
    boundary: torch.Tensor

    def scalars(self) -> dict[str, float]:
        return {
            "loss": float(self.total.detach()),
            "interior": float(self.interior.detach()),
            "smoothness": float(self.smoothness.detach()),
            "boundary": float(self.boundary.detach()),
        }


def burgers_loss(model: BurgersAnsatz, z: torch.Tensor, config: ExperimentConfig) -> LossComponents:
    residual = burgers_residual(model, z, config.lambda_value)
    residual_z = derivative(residual, z)
    interior = torch.mean(residual.square())
    smoothness = torch.mean(residual_z.square())

    boundary_z = torch.tensor(
        [[config.z_max]], dtype=z.dtype, device=z.device, requires_grad=True
    )
    if config.asymptotics == "exact":
        boundary = model.network_part(boundary_z).square().mean()
    else:
        boundary_profile = model(boundary_z)
        boundary_dz = derivative(boundary_profile, boundary_z)
        boundary = (boundary_dz / torch.cosh(boundary_z)).square().mean()

    total = (
        config.interior_weight * interior
        + config.smoothness_weight * smoothness
        + config.boundary_weight * boundary
    )
    return LossComponents(total, interior, smoothness, boundary)


def exact_profile(y: np.ndarray | float, lambda_value: float) -> np.ndarray:
    """Return the odd exact profile by solving x + x**p = abs(y), U=-sign(y)x."""

    values = np.asarray(y, dtype=np.float64)
    if lambda_value <= 0:
        raise ValueError("lambda_value must be positive")
    power = 1.0 + 1.0 / lambda_value

    def positive_root(target: float) -> float:
        if target == 0.0:
            return 0.0
        upper = max(1.0, target ** (1.0 / power))
        return brentq(
            lambda x: x + x**power - target,
            0.0,
            upper,
            xtol=5e-324,
            rtol=4.0 * np.finfo(np.float64).eps,
        )

    roots = np.fromiter(
        (positive_root(float(target)) for target in np.abs(values).flat),
        dtype=np.float64,
        count=values.size,
    ).reshape(values.shape)
    return -np.sign(values) * roots


def sample_collocation(config: ExperimentConfig, generator: torch.Generator) -> torch.Tensor:
    unit = torch.rand(
        (config.batch_size, 1),
        generator=generator,
        dtype=torch.float64,
        device=config.device,
    )
    if config.sampling == "chebyshev":
        # The arcsine quantile clusters random draws at both endpoints.
        unit = (0.5 * torch.pi * unit).sin().square()
    return (config.z_max * unit).requires_grad_(True)
