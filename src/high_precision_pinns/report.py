from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .burgers import burgers_residual, exact_profile
from .config import ExperimentConfig
from .models import BurgersAnsatz


def _evaluation_y(config: ExperimentConfig) -> np.ndarray:
    if config.eval_points < 2:
        return np.array([0.0])
    maximum = float(np.sinh(config.z_max))
    positive = np.geomspace(1e-10, maximum, config.eval_points - 1)
    return np.concatenate(([0.0], positive))


def _plot_history(history_path: Path, output_path: Path) -> None:
    if not history_path.exists():
        return
    with history_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return
    steps = np.array([int(row["step"]) for row in rows])
    fig, axis = plt.subplots(figsize=(6.4, 4.0))
    for name in ("loss", "interior", "smoothness", "boundary"):
        axis.semilogy(steps, [float(row[name]) for row in rows], label=name)
    axis.set(xlabel="optimizer step", ylabel="loss", title="Burgers training trajectory")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def create_report(model: BurgersAnsatz, config: ExperimentConfig, output: Path) -> dict[str, float]:
    y = _evaluation_y(config)
    device = next(model.parameters()).device
    z = torch.from_numpy(np.arcsinh(y)).to(device=device).reshape(-1, 1).requires_grad_(True)
    predicted_tensor = model(z)
    residual_tensor = burgers_residual(model, z, config.lambda_value)
    predicted = predicted_tensor.detach().cpu().numpy().ravel()
    residual = residual_tensor.detach().cpu().numpy().ravel()
    reference = exact_profile(y, config.lambda_value)
    error = predicted - reference

    np.savez_compressed(
        output / "profile.npz",
        y=y,
        z=np.arcsinh(y),
        predicted=predicted,
        reference=reference,
        error=error,
        residual=residual,
    )

    nonzero = y > 0
    fig, axis = plt.subplots(figsize=(6.4, 4.0))
    axis.semilogx(y[nonzero], -reference[nonzero], label="exact -U", linewidth=2)
    axis.semilogx(y[nonzero], -predicted[nonzero], "--", label="PINN -U")
    axis.set(xlabel="y", ylabel="-U(y)", title="Self-similar Burgers profile")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "profile.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.4, 4.0))
    axis.loglog(y[nonzero], np.maximum(np.abs(error[nonzero]), 1e-30))
    axis.set(xlabel="y", ylabel="absolute error", title="PINN error against exact profile")
    axis.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "error.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.4, 4.0))
    axis.loglog(y[nonzero], np.maximum(np.abs(residual[nonzero]), 1e-30))
    axis.set(xlabel="y", ylabel="absolute PDE residual", title="Burgers equation residual")
    axis.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "residual.png", dpi=180)
    plt.close(fig)

    _plot_history(output / "history.csv", output / "loss.png")
    reference_norm = float(np.linalg.norm(reference))
    return {
        "max_abs_error": float(np.max(np.abs(error))),
        "relative_l2_error": float(np.linalg.norm(error) / reference_norm),
        "max_abs_residual": float(np.max(np.abs(residual))),
        "rms_residual": float(np.sqrt(np.mean(residual**2))),
    }
