from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from high_precision_pinns.config import ExperimentConfig
from high_precision_pinns.optim import QuasiNewtonResult
from high_precision_pinns.train import train


def test_training_continues_after_a_short_optimizer_segment() -> None:
    accepted_parameters: list[np.ndarray] = []
    segment_results = iter((1, 0, 2))

    def solve(objective, x, max_iterations, *, hessian_inverse, callback):
        assert max_iterations == 2
        assert hessian_inverse is None
        if accepted_parameters:
            np.testing.assert_array_equal(x, accepted_parameters[-1])

        iterations = next(segment_results)
        for step in range(1, iterations + 1):
            x = x + 1e-4
            value, gradient = objective(x)
            callback(step, value, gradient)
        accepted_parameters.append(x.copy())
        value, gradient = objective(x)
        return QuasiNewtonResult(x, value, gradient, np.eye(len(x)), iterations, 0)

    with TemporaryDirectory() as directory:
        config = ExperimentConfig(
            steps=3, resample_every=2, log_every=1, batch_size=4,
            width=2, depth=2, output_dir=directory,
        )
        with (
            patch("high_precision_pinns.train.ssbroyden1", side_effect=solve),
            patch("high_precision_pinns.train.create_report", return_value={}),
        ):
            metrics = train(config)

        assert metrics["steps"] == 3
        assert metrics["line_search_restarts"] == 2
        history = (Path(directory) / "history.csv").read_text().splitlines()
        assert [line.split(",")[0] for line in history[1:]] == ["1", "2", "3"]
