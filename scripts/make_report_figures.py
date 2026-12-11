"""Verify downloaded Burgers runs and render figures for the report and slides."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.ticker import LogLocator
import numpy as np
import torch

from high_precision_pinns.config import ExperimentConfig, load_config
from high_precision_pinns.models import BurgersAnsatz


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "server_burgers"
FIGURES = ROOT / "figures"
BASELINES = (
    ("paper_exact_lambda05", r"Exact, $\lambda=0.5$", "#007276", "-"),
    ("paper_exact_lambda04", r"Exact, $\lambda=0.4$", "#007276", "--"),
    ("paper_weak_lambda05", r"Weak, $\lambda=0.5$", "#a54224", "-"),
    ("paper_weak_lambda04", r"Weak, $\lambda=0.4$", "#a54224", "--"),
)
EXTENSIONS = (
    ("paper_exact_lambda05", "Plain + uniform", "#475569"),
    ("chebyshev_exact_lambda05", "Plain + Chebyshev", "#6b50a1"),
    ("fourier_exact_lambda05", "Fourier + uniform", "#007276"),
    ("fourier_chebyshev_exact_lambda05", "Fourier + Chebyshev", "#3181a6"),
    ("kan_exact_lambda05", "KAN + uniform", "#a54224"),
)


@dataclass
class Run:
    config: ExperimentConfig
    model: BurgersAnsatz
    metrics: dict[str, float]
    step: np.ndarray
    loss: np.ndarray
    data: dict[str, np.ndarray]


def verify_run(name: str) -> Run:
    directory = RESULTS / name
    if not directory.is_dir():
        directory = RESULTS.parent / name.removeprefix("paper_")
    config = load_config(directory / "config.yaml")
    metrics = json.loads((directory / "metrics.json").read_text())
    with (directory / "history.csv").open(newline="") as file:
        history = list(csv.DictReader(file))
    step = np.array([int(row["step"]) for row in history])
    loss = np.array([float(row["loss"]) for row in history])
    assert int(step[-1]) == metrics["steps"] == config.steps == 20_000, name
    checkpoint = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    assert ExperimentConfig(**checkpoint["config"]) == config, name
    model = BurgersAnsatz(
        config.lambda_value,
        config.asymptotics,
        width=config.width,
        depth=config.depth,
        cutoff_power=config.cutoff_power,
        architecture=config.architecture,
        z_max=config.z_max,
    ).double()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    assert sum(parameter.numel() for parameter in model.parameters()) == metrics["parameter_count"]
    with np.load(directory / "profile.npz") as profile:
        data = {key: profile[key] for key in ("y", "z", "predicted", "reference", "residual")}
    assert all(values.shape == (config.eval_points,) for values in data.values()), name
    assert all(np.isfinite(values).all() for values in data.values()), name
    with torch.no_grad():
        actual = model(torch.from_numpy(data["z"]).reshape(-1, 1)).numpy().ravel()
    # The weak polynomial ansatz amplifies CPU/GPU roundoff through cancellation.
    rtol, atol = (5e-12, 5e-11) if config.asymptotics == "weak" else (1e-13, 2e-12)
    np.testing.assert_allclose(actual, data["predicted"], rtol=rtol, atol=atol, err_msg=name)
    error = data["predicted"] - data["reference"]
    np.testing.assert_allclose(
        np.linalg.norm(error) / np.linalg.norm(data["reference"]),
        metrics["relative_l2_error"],
        rtol=1e-12,
        atol=0,
        err_msg=name,
    )
    np.testing.assert_allclose(
        np.sqrt(np.mean(data["residual"] ** 2)), metrics["rms_residual"],
        rtol=1e-12, atol=0, err_msg=name,
    )
    return Run(config, model, metrics, step, loss, data)


def save(figure: plt.Figure, name: str) -> None:
    figure.savefig(FIGURES / f"{name}.png", dpi=260, facecolor="white")
    plt.close(figure)


def plot_heatmaps(run: Run) -> None:
    """Reconstruct physical fields at the saved, fixed profile test locations."""
    t = np.linspace(0.9, 0.995, 161)
    tau = 1.0 - t[:, None]
    lam = run.config.lambda_value
    y = run.data["y"]
    z = torch.from_numpy(run.data["z"]).reshape(-1, 1).requires_grad_(True)
    profile = run.model(z)
    profile_z = torch.autograd.grad(profile.sum(), z)[0].detach().numpy().ravel()

    velocity_scale = tau**lam
    velocity_right = velocity_scale * run.data["predicted"]
    exact_velocity_right = velocity_scale * run.data["reference"]
    relative_error = np.linalg.norm(velocity_right - exact_velocity_right, axis=1)
    relative_error /= np.linalg.norm(exact_velocity_right, axis=1)
    np.testing.assert_allclose(relative_error, run.metrics["relative_l2_error"], rtol=1e-6)

    assert lam == 0.5
    # The exact profile has U = -q, with q + q**3 = y and U_y = -1 / (1 + 3*q**2).
    slope_right = np.abs(profile_z / np.cosh(run.data["z"])) / tau
    exact_slope_right = 1.0 / (tau * (1.0 + 3.0 * run.data["reference"] ** 2))

    # Keep all test sites that can enter the displayed window, plus one outer cell.
    x_limit = 0.04
    width = tau ** (1.0 + lam)
    stop = np.searchsorted(y, x_limit / width[-1, 0], side="right") + 1

    def reflect(values: np.ndarray, sign: int) -> np.ndarray:
        return np.concatenate((sign * values[..., 1:stop][..., ::-1], values[..., :stop]), axis=-1)

    y = reflect(y, -1)
    velocity = reflect(velocity_right, -1)
    exact_velocity = reflect(exact_velocity_right, -1)
    slope = reflect(slope_right, 1)
    exact_slope = reflect(exact_slope_right, 1)
    visible = np.abs(width * y) <= x_limit
    assert np.isfinite(velocity).all() and np.isfinite(slope).all() and np.min(slope) > 0

    # Cell edges follow the physical positions x_i(t) of the fixed y_i.
    # Cell colors come from values at the mapped test sites.
    y_edges = np.concatenate((
        [y[0] - 0.5 * (y[1] - y[0])],
        0.5 * (y[:-1] + y[1:]),
        [y[-1] + 0.5 * (y[-1] - y[-2])],
    ))
    t_edges = np.concatenate(([t[0]], 0.5 * (t[:-1] + t[1:]), [t[-1]]))
    x_mesh = (1.0 - t_edges[:, None]) ** (1.0 + lam) * y_edges
    t_mesh = np.broadcast_to(t_edges[:, None], x_mesh.shape)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.15), layout="constrained", sharey=True)
    velocity_limit = float(np.max(np.abs(velocity[visible])))
    velocity_plot = axes[0].pcolormesh(
        x_mesh, t_mesh, velocity, shading="flat", cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-velocity_limit, vcenter=0.0, vmax=velocity_limit),
    )
    slope_plot = axes[1].pcolormesh(
        x_mesh, t_mesh, slope, shading="flat", cmap="magma",
        norm=LogNorm(vmin=float(np.min(slope[visible])), vmax=float(np.max(slope[visible]))),
    )
    axes[0].set(title=r"Velocity $u(x,t)$", ylabel="Time $t$")
    axes[1].set(title=r"Slope magnitude $|u_x(x,t)|$")
    for axis in axes:
        axis.set(xlabel="Physical position $x$", xlim=(-x_limit, x_limit), ylim=(t[0], t[-1]))
        axis.set_xticks([-0.04, -0.02, 0, 0.02, 0.04])
        axis.set_yticks([0.90, 0.92, 0.94, 0.96, 0.98, 0.995])
    fig.colorbar(velocity_plot, ax=axes[0], shrink=0.91)
    fig.colorbar(slope_plot, ax=axes[1], shrink=0.91, label="Log scale")
    save(fig, "burgers_spacetime")

    plot_heatmap_comparison(
        x_mesh, t_mesh, visible, x_limit, (exact_velocity, exact_slope), (velocity, slope),
        name="burgers_spacetime_comparison",
    )
    plot_heatmap_comparison(
        x_mesh, t_mesh, visible, x_limit, (exact_velocity,), (velocity,),
        name="burgers_test_velocity",
    )
    print("Reconstructed velocity relative L2 on all test sites", f"{relative_error[-1]:.6e}")


def plot_heatmap_comparison(
    x_mesh: np.ndarray,
    t_mesh: np.ndarray,
    visible: np.ndarray,
    x_limit: float,
    reference: tuple[np.ndarray, ...],
    predicted: tuple[np.ndarray, ...],
    *,
    name: str,
) -> None:
    rows = len(reference)
    fig, axes = plt.subplots(
        rows, 3, figsize=(10.5, 3.9) if rows == 2 else (9.0, 2.75),
        sharex=True, sharey=True, squeeze=False, layout="constrained",
    )
    for row, (exact, pinn, label, cmap, floor) in enumerate(zip(
        reference,
        predicted,
        ("Velocity", r"Slope $|u_x|$"),
        ("RdBu_r", "magma"),
        (1e-14, 1e-12),
    )):
        if row == 0:
            limit = float(max(np.abs(exact[visible]).max(), np.abs(pinn[visible]).max()))
            norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        else:
            norm = LogNorm(vmin=min(exact[visible].min(), pinn[visible].min()),
                           vmax=max(exact[visible].max(), pinn[visible].max()))
        for col, values in enumerate((exact, pinn)):
            field = axes[row, col].pcolormesh(x_mesh, t_mesh, values, shading="flat",
                                            cmap=cmap, norm=norm)
        fig.colorbar(field, ax=axes[row, :2], shrink=0.90, pad=0.02)

        error = np.abs(pinn - exact)
        peak = float(error[visible].max())
        difference = axes[row, 2].pcolormesh(
            x_mesh, t_mesh, np.maximum(error, floor), shading="flat", cmap="viridis",
            norm=LogNorm(vmin=floor, vmax=max(peak, 10.0 * floor)),
        )
        fig.colorbar(
            difference, ax=axes[row, 2], shrink=0.90, pad=0.02,
            ticks=LogLocator(base=10, numticks=4),
        )
        axes[row, 0].set_ylabel("Time $t$" if rows == 1 else f"{label}\nTime $t$")

    for axis, title in zip(axes[0], ("Exact reference", "PINN prediction", "Absolute difference")):
        axis.set_title(title)
    fig.supxlabel(r"Physical position $x$")
    for axis in axes.flat:
        axis.set(xlim=(-x_limit, x_limit), ylim=(t_mesh[0, 0], t_mesh[-1, 0]))
        axis.set_xticks([-0.04, 0, 0.04])
        axis.set_yticks([0.9, 0.95, 0.995])
    save(fig, name)


def plot_reproduction(runs: dict[str, Run]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.15), layout="constrained")
    for name, label, color, style in BASELINES:
        run = runs[name]
        axes[0].semilogy(run.step, run.loss, label=label, color=color, linestyle=style)
        positive = run.data["y"] > 0.0
        reference = run.data["reference"][positive]
        relative = np.abs(run.data["predicted"][positive] - reference) / np.abs(reference)
        axes[1].loglog(
            run.data["y"][positive], np.maximum(relative, 1e-16), color=color, linestyle=style
        )
    axes[0].set(title="Convergence", xlabel="Accepted optimizer step", ylabel="Training loss")
    axes[0].set_xticks([0, 5000, 10000, 15000, 20000])
    axes[1].set(title="Reference profile agreement", xlabel="Profile coordinate $y$",
                ylabel="Pointwise relative error")
    axes[0].legend(frameon=False, fontsize=9)
    for axis in axes:
        axis.grid(alpha=0.22)
    save(fig, "burgers_reproduction")


def plot_extensions(runs: dict[str, Run]) -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 4.15), layout="constrained", gridspec_kw={"width_ratios": (1.1, 1)}
    )
    for name, label, color in EXTENSIONS:
        run = runs[name]
        if run.config.sampling == "uniform":
            axes[0].semilogy(run.step, run.loss, label=label.removesuffix(" + uniform"), color=color)
    axes[0].set(title="Uniform-sampling architecture runs", xlabel="Accepted optimizer step",
                ylabel="Training loss")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].grid(alpha=0.22)
    for index, (name, label, color) in enumerate(EXTENSIONS):
        residual = runs[name].metrics["rms_residual"]
        axes[1].scatter(residual, index, color=color, s=60, zorder=3)
    axes[1].set(title="Residual on the shared grid", xlabel="RMS profile-equation residual",
                xscale="log")
    axes[1].set_yticks(range(len(EXTENSIONS)), [row[1] for row in EXTENSIONS])
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", which="both", alpha=0.22)
    save(fig, "burgers_extensions")


def plot_profile_evaluation(run: Run) -> None:
    """Show the learned curve and both checks on the saved evaluation grid."""
    y = run.data["y"]
    near = y <= 10
    positive = y > 0
    # Both profiles are odd. Mirror the saved positive half to show the front.
    positions = np.concatenate((-y[near][1:][::-1], y[near]))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), layout="constrained")
    for name, label, color, style in (
        ("reference", "Exact reference", "#475569", "-"),
        ("predicted", "Fourier PINN", "#007276", "--"),
    ):
        values = run.data[name][near]
        axes[0].plot(positions, np.concatenate((-values[1:][::-1], values)),
                     style, color=color, label=label, linewidth=1.8)

    floor = 1e-16
    absolute_error = np.abs(run.data["predicted"] - run.data["reference"])
    axes[1].loglog(y[positive], np.maximum(absolute_error[positive], floor), color="#007276")
    axes[2].loglog(y[positive], np.maximum(np.abs(run.data["residual"][positive]), floor),
                   color="#694688")
    axes[0].set(title="Profile near the center", ylabel=r"$U(y)$")
    axes[0].legend(frameon=False, loc="upper right", fontsize=9)
    axes[1].set(title="Difference from reference", ylabel=r"$|U_{\rm PINN}-U^\star|$")
    axes[2].set(title="Profile-equation residual", ylabel=r"$|R|$")
    for axis in axes:
        axis.set_xlabel(r"Profile position $y$")
        axis.grid(alpha=0.22)
    save(fig, "burgers_profile_evaluation")


def main() -> None:
    torch.set_num_threads(1)
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 12})
    FIGURES.mkdir(exist_ok=True)
    names = {row[0] for row in BASELINES} | {row[0] for row in EXTENSIONS}
    runs = {name: verify_run(name) for name in sorted(names)}
    reference = runs["paper_exact_lambda05"].data
    for name, *_ in EXTENSIONS:
        np.testing.assert_array_equal(runs[name].data["y"], reference["y"])
        np.testing.assert_array_equal(runs[name].data["reference"], reference["reference"])
        print(
            name, "loss", f"{runs[name].loss[-1]:.4e}", "RMS",
            f"{runs[name].metrics['rms_residual']:.4e}",
        )
    plot_heatmaps(runs["fourier_exact_lambda05"])
    plot_profile_evaluation(runs["fourier_exact_lambda05"])
    plot_reproduction(runs)
    plot_extensions(runs)


if __name__ == "__main__":
    main()
