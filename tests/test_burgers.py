from dataclasses import replace

import numpy as np
import torch

from high_precision_pinns.burgers import burgers_loss, burgers_residual, exact_profile, sample_collocation
from high_precision_pinns.config import ExperimentConfig
from high_precision_pinns.models import BurgersAnsatz


def test_exact_profile_matches_proposal_table() -> None:
    y = np.array([1.0, 10.0, 1e3, 1e6, 1e12])
    expected_05 = np.array([-0.6823, -2.0, -9.9667, -99.997, -10000.0])
    expected_04 = np.array([-0.7053, -1.8228, -7.1821, -51.794, -2682.7])
    np.testing.assert_allclose(exact_profile(y, 0.5), expected_05, rtol=6e-5, atol=6e-5)
    np.testing.assert_allclose(exact_profile(y, 0.4), expected_04, rtol=6e-5, atol=6e-5)


def test_exact_profile_is_odd_and_satisfies_implicit_equation() -> None:
    y = np.array([-100.0, -1.0, 0.0, 1.0, 100.0])
    for lambda_value in (0.4, 0.5):
        profile = exact_profile(y, lambda_value)
        np.testing.assert_allclose(profile, -exact_profile(-y, lambda_value), atol=1e-14)
        x = np.abs(profile)
        np.testing.assert_allclose(x + x ** (1 + 1 / lambda_value), np.abs(y), rtol=2e-14)


def test_ansatz_is_odd() -> None:
    torch.set_default_dtype(torch.float64)
    z = torch.tensor([[0.2], [1.0], [3.0]])
    for asymptotics in ("weak", "exact"):
        model = BurgersAnsatz(0.4, asymptotics)
        torch.testing.assert_close(model(z), -model(-z))


def test_exact_ansatz_residual_is_finite_at_origin() -> None:
    torch.set_default_dtype(torch.float64)
    model = BurgersAnsatz(0.5, "exact")
    z = torch.tensor([[0.0], [1e-12], [1.0]], requires_grad=True)
    residual = burgers_residual(model, z, 0.5)
    assert bool(torch.isfinite(residual).all())


def test_fourier_ansatz_keeps_parity_and_supports_the_physics_loss() -> None:
    config = ExperimentConfig(architecture="fourier")
    model = BurgersAnsatz(0.5, "exact", architecture="fourier").double()
    z = torch.tensor([[0.0], [0.2], [1.0], [30.0]], dtype=torch.float64, requires_grad=True)

    torch.testing.assert_close(model(z), -model(-z))
    loss = burgers_loss(model, z, config).total
    assert bool(torch.isfinite(loss))
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all())


def test_chebyshev_sampling_clusters_at_both_ends() -> None:
    config = ExperimentConfig(batch_size=2_048)
    uniform = sample_collocation(config, torch.Generator().manual_seed(0))
    clustered = sample_collocation(
        replace(config, sampling="chebyshev"), torch.Generator().manual_seed(0)
    )

    expected_uniform = config.z_max * torch.rand(
        (config.batch_size, 1), generator=torch.Generator().manual_seed(0), dtype=torch.float64
    )
    torch.testing.assert_close(uniform, expected_uniform, rtol=0, atol=0)
    assert clustered.shape == uniform.shape and clustered.requires_grad and clustered.is_leaf
    assert bool(((clustered >= 0) & (clustered <= config.z_max)).all())
    assert int((clustered < 0.1 * config.z_max).sum()) > int((uniform < 0.1 * config.z_max).sum())
    assert int((clustered > 0.9 * config.z_max).sum()) > int((uniform > 0.9 * config.z_max).sum())


def test_exact_reference_has_machine_precision_residual() -> None:
    class ExactModel(torch.nn.Module):
        def forward(self, z: torch.Tensor) -> torch.Tensor:
            # lambda=0.5 has y=x+x^3; Newton solves it differentiably.
            y = torch.sinh(z)
            x = torch.pow(torch.abs(y) + 1e-30, 1 / 3)
            for _ in range(12):
                x = x - (x + x**3 - torch.abs(y)) / (1 + 3 * x**2)
            return -torch.sign(y) * x

    z = torch.linspace(0.01, 20.0, 200).reshape(-1, 1).requires_grad_(True)
    residual = burgers_residual(ExactModel(), z, 0.5)
    assert float(residual.abs().max()) < 2e-12
