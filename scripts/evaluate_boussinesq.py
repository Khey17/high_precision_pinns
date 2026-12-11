"""Compare the authors' 2D Boussinesq checkpoints on the grid used by their notebook."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm
from torch import nn


UPSTREAM_COMMIT = "466370c4f826503f6b9147dcc60e39222398acea"
CHECKPOINT_URL = (
    "https://raw.githubusercontent.com/RoyWangyx/"
    f"High-precision-PINNs-unbounded-domains-/{UPSTREAM_COMMIT}"
)
RESIDUAL_NAMES = ("vorticity", "phi", "psi", "divergence", "curl", "compatibility")


class ProfileMLP(nn.Module):
    """Match the layer names, dimensions, and reflection symmetry of the checkpoint."""

    def __init__(self, odd: bool):
        super().__init__()
        widths = (2, 30, 30, 30, 30, 30, 30, 1)
        self.FC_dict = nn.ModuleDict({
            f"layer {index}": nn.Linear(n_in, n_out, dtype=torch.float64)
            for index, (n_in, n_out) in enumerate(zip(widths, widths[1:]), start=1)
        })
        self.reflection_sign = -1 if odd else 1

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        mirrored = torch.stack((-z[:, 0], z[:, 1]), dim=1)
        values = torch.cat((z, mirrored), dim=0)
        layers = list(self.FC_dict.values())
        for layer in layers[:-1]:
            values = nn.functional.silu(layer(values))
        direct, reflected = layers[-1](values).squeeze(-1).chunk(2)
        return (direct + self.reflection_sign * reflected) / 2


class VorticityProfile(nn.Module):
    def __init__(self):
        super().__init__()
        self.pinn_y1y1 = ProfileMLP(odd=True)
        self.pinn_y1y2 = ProfileMLP(odd=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z1, z2 = z.unbind(dim=1)
        return -z1 + self.pinn_y1y2(z) * z1 * z2 + self.pinn_y1y1(z) * z1.square()


def load_checkpoint(folder: Path, filename: str):
    path = folder / filename
    if not path.exists():
        print(f"Downloading {filename}", flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as temporary:
            download = Path(temporary) / filename
            with urlopen(f"{CHECKPOINT_URL}/{filename}", timeout=30) as response:
                with download.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            value = torch.load(download, map_location="cpu", weights_only=True)
            download.replace(path)
            return value
    return torch.load(path, map_location="cpu", weights_only=True)


def evaluate(
    folder: Path, suffix: str, grid: np.ndarray, device: torch.device
) -> tuple[dict, np.ndarray, np.ndarray]:
    models = {
        "w": VorticityProfile(),
        "phi": ProfileMLP(odd=True),
        "psi": ProfileMLP(odd=False),
        "u1": ProfileMLP(odd=True),
        "u2": ProfileMLP(odd=False),
    }
    flat_grid = grid.reshape(-1, 2)
    z = torch.as_tensor(np.arcsinh(flat_grid), device=device).requires_grad_()
    scale = torch.cosh(z).detach()
    fields = {}
    derivatives = {}
    for name, model in models.items():
        model.load_state_dict(load_checkpoint(folder, f"model_{name}_weights{suffix}.pth"))
        model.to(device).eval().requires_grad_(False)
        prediction = model(z)
        gradient = torch.autograd.grad(prediction.sum(), z)[0]
        fields[name] = prediction.detach()
        derivatives[name] = gradient / scale

    lambda_value = load_checkpoint(folder, f"l{suffix}.pth").item()
    w, phi, psi, u1, u2 = (fields[name] for name in models)
    velocity = torch.stack((u1, u2), dim=1)
    transport = (1 + lambda_value) * torch.as_tensor(flat_grid, device=device) + velocity

    advect_w = (transport * derivatives["w"]).sum(dim=1)
    advect_phi = (transport * derivatives["phi"]).sum(dim=1)
    advect_psi = (transport * derivatives["psi"]).sum(dim=1)
    u1_y1, u1_y2 = derivatives["u1"].unbind(dim=1)
    u2_y1, u2_y2 = derivatives["u2"].unbind(dim=1)
    residuals = torch.stack((
        w + advect_w - phi,
        (2 + u1_y1) * phi + advect_phi + u2_y1 * psi,
        (2 + u2_y2) * psi + advect_psi + u1_y2 * phi,
        u1_y1 + u2_y2,
        w + u1_y2 - u2_y1,
        derivatives["phi"][:, 1] - derivatives["psi"][:, 0],
    ), dim=1)
    if not torch.isfinite(residuals).all() or not torch.isfinite(w).all():
        raise ValueError(f"Checkpoint {suffix} produced nonfinite values")

    rms = residuals.square().mean(dim=0).sqrt().tolist()
    maxima = residuals.abs().amax(dim=0).tolist()
    metrics = {
        "lambda": lambda_value,
        "rms_residual": residuals.square().mean().sqrt().item(),
        "equations": {
            name: {"rms_residual": rms_value, "max_abs_residual": max_value}
            for name, rms_value, max_value in zip(RESIDUAL_NAMES, rms, maxima)
        },
    }
    shape = grid.shape[:2]
    pointwise_rms = residuals.square().mean(dim=1).sqrt().cpu().numpy().reshape(shape)
    return metrics, w.cpu().numpy().reshape(shape), pointwise_rms


def plot_comparison(output: Path, grid: np.ndarray, evaluations: list) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10, 5.2), layout="constrained", sharex=True, sharey=True)
    vorticity_max = max(np.abs(item[1]).max() for item in evaluations)
    residual_max = max(item[2].max() for item in evaluations)
    residual_min = residual_max * 1e-7
    y1 = grid[0, :, 0]
    y2 = grid[:, 0, 1]
    for row, (label, evaluation) in enumerate(zip(("Adam", "Adam + SSBroyden"), evaluations)):
        metrics, vorticity, residual = evaluation
        profile_plot = axes[row, 0].pcolormesh(
            y1, y2, vorticity, shading="nearest", cmap="RdBu_r",
            vmin=-vorticity_max, vmax=vorticity_max,
        )
        residual_plot = axes[row, 1].pcolormesh(
            y1, y2, np.maximum(residual, residual_min), shading="nearest",
            cmap="magma", norm=LogNorm(vmin=residual_min, vmax=residual_max),
        )
        axes[row, 0].set_title(f"{label} · Vorticity")
        axes[row, 1].set_title(f"{label} · RMS residual {metrics['rms_residual']:.2e}")
        axes[row, 0].set_ylabel(r"$y_2$")
    for axis in axes[-1]:
        axis.set_xlabel(r"$y_1$")
    for axis in axes.flat:
        axis.set(xlim=(y1[0], y1[-1]), ylim=(y2[0], y2[-1]), aspect="equal")
    figure.colorbar(profile_plot, ax=axes[:, 0], label=r"$\Omega(y_1,y_2)$")
    figure.colorbar(residual_plot, ax=axes[:, 1], label="Pointwise RMS over six equations")
    figure.suptitle("2D Boussinesq · Evaluation of authors’ checkpoints")
    figure.savefig(output / "checkpoint_comparison.png", dpi=200)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/boussinesq_checkpoints"))
    parser.add_argument("--checkpoints", type=Path, help="Checkpoint cache, defaults to OUTPUT/weights")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires a visible CUDA GPU and a CUDA-enabled PyTorch build")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Evaluating on {device_name}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    weights = args.checkpoints or args.output / "weights"
    weights.mkdir(parents=True, exist_ok=True)

    # Match the released notebook's plot domain and resolution in y coordinates.
    y1 = np.linspace(-20.0, 20.0, 100)
    y2 = np.linspace(0.0, 20.0, 50)
    grid = np.stack(np.meshgrid(y1, y2), axis=-1)
    print("Evaluating Adam checkpoint", flush=True)
    adam = evaluate(weights, "9999final", grid, device)
    print("Evaluating final SSBroyden checkpoint", flush=True)
    final = evaluate(weights, "40000final", grid, device)
    plot_comparison(args.output, grid, [adam, final])
    summary = {
        "upstream_commit": UPSTREAM_COMMIT,
        "device": args.device,
        "grid": {"y1": [-20, 20, 100], "y2": [0, 20, 50]},
        "adam_10000": adam[0],
        "adam_10000_ssbroyden_40000": final[0],
        "rms_residual_reduction_factor": adam[0]["rms_residual"] / final[0]["rms_residual"],
    }
    serialized = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
