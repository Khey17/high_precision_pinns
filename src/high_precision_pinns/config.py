from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass
class ExperimentConfig:
    """All knobs needed to reproduce a Burgers experiment."""

    lambda_value: float = 0.5
    asymptotics: Literal["weak", "exact"] = "exact"
    z_max: float = 30.0
    cutoff_power: int = 15
    width: int = 20
    depth: int = 4
    batch_size: int = 10_000
    steps: int = 20_000
    resample_every: int = 1_000
    log_every: int = 100
    seed: int = 0
    optimizer: Literal["ssbroyden1", "adam"] = "ssbroyden1"
    learning_rate: float = 1e-3
    interior_weight: float = 0.1
    smoothness_weight: float = 0.1
    boundary_weight: float = 1.0
    eval_points: int = 4_096
    device: str = "cpu"
    output_dir: str = "results/exact_lambda05"
    architecture: Literal["mlp", "fourier", "kan"] = "mlp"
    sampling: Literal["uniform", "chebyshev"] = "uniform"

    def validate(self) -> None:
        if self.lambda_value <= 0:
            raise ValueError("lambda_value must be positive")
        if self.asymptotics not in {"weak", "exact"}:
            raise ValueError("asymptotics must be 'weak' or 'exact'")
        if self.architecture not in {"mlp", "fourier", "kan"}:
            raise ValueError("architecture must be 'mlp', 'fourier', or 'kan'")
        if self.sampling not in {"uniform", "chebyshev"}:
            raise ValueError("sampling must be 'uniform' or 'chebyshev'")
        if self.depth < 2 or self.width < 1:
            raise ValueError("depth must be >= 2 and width must be positive")
        for name in ("batch_size", "steps", "resample_every", "log_every", "eval_points"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("device must be 'cpu' or 'cuda'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")


def load_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    allowed = {field.name for field in fields(ExperimentConfig)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown config keys: {', '.join(unknown)}")
    config = ExperimentConfig(**raw)
    config.validate()
    return config
