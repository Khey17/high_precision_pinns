from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from .burgers import burgers_loss, sample_collocation
from .config import ExperimentConfig
from .models import BurgersAnsatz
from .optim import ssbroyden1
from .report import create_report


def _set_parameters(model: torch.nn.Module, values: np.ndarray) -> None:
    first_parameter = next(model.parameters())
    vector = torch.from_numpy(values).to(device=first_parameter.device, dtype=torch.float64)
    vector_to_parameters(vector, model.parameters())


def _flat_parameters(model: torch.nn.Module) -> np.ndarray:
    return parameters_to_vector(model.parameters()).detach().cpu().numpy().copy()


def _write_history(path: Path, history: list[dict[str, float]]) -> None:
    if not history:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def train(config: ExperimentConfig) -> dict[str, float | int | str]:
    config.validate()
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' was requested, but PyTorch cannot see a CUDA GPU")
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)

    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config.save(output / "config.yaml")

    model = BurgersAnsatz(
        config.lambda_value,
        config.asymptotics,
        width=config.width,
        depth=config.depth,
        cutoff_power=config.cutoff_power,
        architecture=config.architecture,
        z_max=config.z_max,
    ).to(config.device)
    generator = torch.Generator(device=config.device).manual_seed(config.seed)
    history: list[dict[str, float]] = []
    history_path = output / "history.csv"
    started = time.perf_counter()
    line_search_restarts = 0

    if config.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        z = sample_collocation(config, generator)
        for step in range(1, config.steps + 1):
            if step > 1 and (step - 1) % config.resample_every == 0:
                z = sample_collocation(config, generator)
            optimizer.zero_grad(set_to_none=True)
            components = burgers_loss(model, z, config)
            components.total.backward()
            optimizer.step()
            if step == 1 or step % config.log_every == 0 or step == config.steps:
                row = {"step": step, "elapsed_seconds": time.perf_counter() - started, **components.scalars()}
                history.append(row)
                print(
                    f"step={step:6d} loss={row['loss']:.6e} "
                    f"Li={row['interior']:.3e} Ls={row['smoothness']:.3e} Lb={row['boundary']:.3e}",
                    flush=True,
                )
    else:
        parameters = _flat_parameters(model)
        hessian_inverse: np.ndarray | None = None
        global_step = 0
        consecutive_stalls = 0

        while global_step < config.steps:
            z = sample_collocation(config, generator)
            segment_steps = min(config.resample_every, config.steps - global_step)

            def objective(values: np.ndarray) -> tuple[float, np.ndarray]:
                _set_parameters(model, values)
                model.zero_grad(set_to_none=True)
                components = burgers_loss(model, z, config)
                components.total.backward()
                gradient = parameters_to_vector(
                    [parameter.grad for parameter in model.parameters()]
                ).detach().cpu().numpy().copy()
                return float(components.total.detach()), gradient

            segment_start = global_step

            def callback(local_step: int, _value: float, _gradient: np.ndarray) -> None:
                step = segment_start + local_step
                if step == 1 or step % config.log_every == 0 or step == config.steps:
                    with torch.enable_grad():
                        components = burgers_loss(model, z, config)
                    row = {"step": step, "elapsed_seconds": time.perf_counter() - started, **components.scalars()}
                    history.append(row)
                    print(
                        f"step={step:6d} loss={row['loss']:.6e} "
                        f"Li={row['interior']:.3e} Ls={row['smoothness']:.3e} Lb={row['boundary']:.3e}",
                        flush=True,
                    )

            result = ssbroyden1(
                objective,
                parameters,
                segment_steps,
                hessian_inverse=hessian_inverse,
                callback=callback,
            )
            parameters = result.x
            _set_parameters(model, parameters)
            global_step += result.iterations
            _write_history(history_path, history)
            consecutive_stalls = consecutive_stalls + 1 if result.iterations == 0 else 0
            if result.iterations < segment_steps:
                if consecutive_stalls >= 3:
                    raise RuntimeError(
                        f"SSBroyden1 took no steps on three consecutive batches "
                        f"at step {global_step}/{config.steps}."
                    )
                hessian_inverse = None
                line_search_restarts += 1
                print(
                    f"Line search stopped at step {global_step}/{config.steps}. "
                    "Keeping the last accepted weights and restarting on a fresh batch.",
                    flush=True,
                )
                continue
            hessian_inverse = 0.5 * (result.hess_inv + result.hess_inv.T)
            try:
                np.linalg.cholesky(hessian_inverse)
            except np.linalg.LinAlgError:
                hessian_inverse = None

    elapsed = time.perf_counter() - started
    _write_history(history_path, history)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config.to_dict(),
            "dtype": "float64",
        },
        output / "model.pt",
    )
    metrics = create_report(model, config, output)
    metrics.update(
        {
            "training_seconds": elapsed,
            "steps": config.steps,
            "line_search_restarts": line_search_restarts,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "paper_target_loss": 1e-19 if config.asymptotics == "exact" else 1e-11,
        }
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics
