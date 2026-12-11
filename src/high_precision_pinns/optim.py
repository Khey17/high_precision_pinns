from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import line_search


Objective = Callable[[np.ndarray], tuple[float, np.ndarray]]


@dataclass
class QuasiNewtonResult:
    x: np.ndarray
    fun: float
    jac: np.ndarray
    hess_inv: np.ndarray
    iterations: int
    line_search_failures: int


class _CachedObjective:
    def __init__(self, objective: Objective) -> None:
        self.objective = objective
        self._x: np.ndarray | None = None
        self._value: tuple[float, np.ndarray] | None = None

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        if self._x is None or not np.array_equal(x, self._x):
            value, gradient = self.objective(x)
            self._x = x.copy()
            self._value = (float(value), np.asarray(gradient, dtype=np.float64))
        assert self._value is not None
        return self._value

    def fun(self, x: np.ndarray) -> float:
        return self.value_and_grad(x)[0]

    def grad(self, x: np.ndarray) -> np.ndarray:
        return self.value_and_grad(x)[1]


def _standard_bfgs_update(hessian_inverse: np.ndarray, step: np.ndarray, delta_grad: np.ndarray) -> np.ndarray:
    curvature = float(delta_grad @ step)
    if not np.isfinite(curvature) or curvature < np.finfo(np.float64).tiny:
        return np.eye(len(step), dtype=np.float64)
    scaled_step = step / curvature
    hy = hessian_inverse @ delta_grad
    updated = (
        hessian_inverse
        - np.outer(hy, scaled_step)
        - np.outer(scaled_step, hy)
        + (1.0 + float(delta_grad @ hy) / curvature) * np.outer(step, scaled_step)
    )
    return updated if np.isfinite(updated).all() else np.eye(len(step), dtype=np.float64)


def _ssbroyden1_update(
    hessian_inverse: np.ndarray,
    step: np.ndarray,
    delta_grad: np.ndarray,
    old_grad: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Released-paper SSBroyden1 inverse-Hessian update, with safe fallback."""

    n_parameters = len(step)
    curvature = float(delta_grad @ step)
    # These dot products shrink with the optimizer step. Machine epsilon
    # measures spacing near 1.0, so it is not an absolute curvature floor.
    if not np.isfinite(curvature) or curvature < np.finfo(np.float64).tiny:
        return np.eye(n_parameters, dtype=np.float64)

    rho = 1.0 / curvature
    hy = hessian_inverse @ delta_grad
    yhy = float(delta_grad @ hy)
    if not np.isfinite(yhy) or yhy < np.finfo(np.float64).tiny:
        return _standard_bfgs_update(hessian_inverse, step, delta_grad)

    h = yhy * rho
    b = -alpha * rho * float(step @ old_grad)
    if not np.isfinite(b) or b <= 0.0:
        return _standard_bfgs_update(hessian_inverse, step, delta_grad)

    a = b * h - 1.0
    denominator = 1.0 + a
    if denominator <= 0.0:
        return _standard_bfgs_update(hessian_inverse, step, delta_grad)

    square_root = np.sqrt(abs(a) / denominator)
    rho_minus = min(1.0, h * (1.0 - square_root))
    if abs(a) < 1e-14:
        theta_minus = 0.0
    else:
        theta_minus = (rho_minus - 1.0) / a
    theta_plus = max(1.0, b * (1.0 + square_root))

    if abs(1.0 - b) < 1e-14:
        theta = theta_minus
    else:
        theta_sr1 = 1.0 / (1.0 - b)
        theta = max(theta_minus, theta_sr1) if b > 1.0 else min(theta_plus, theta_sr1)

    sigma = 1.0 + theta * a
    if sigma == 0.0 or not np.isfinite(sigma):
        return _standard_bfgs_update(hessian_inverse, step, delta_grad)
    sigma_nm1 = abs(sigma) ** (1.0 / (1.0 - n_parameters))
    rho_k = min(1.0, 1.0 / b)
    if theta <= 0.0:
        tau = min(rho_k * sigma_nm1, sigma)
    else:
        tau = rho_k * min(sigma_nm1, 1.0 / theta)

    theta_denom = 1.0 + a * theta
    if tau <= 0.0 or theta_denom == 0.0 or not np.isfinite(tau):
        return _standard_bfgs_update(hessian_inverse, step, delta_grad)

    vector = step * rho - hy / yhy
    phi = (1.0 - theta) / theta_denom
    updated = (
        hessian_inverse
        - np.outer(hy, hy) / yhy
        + phi * yhy * np.outer(vector, vector)
    ) / tau + rho * np.outer(step, step)
    updated = 0.5 * (updated + updated.T)
    if not np.all(np.isfinite(updated)):
        return _standard_bfgs_update(hessian_inverse, step, delta_grad)
    return updated


def ssbroyden1(
    objective: Objective,
    x0: np.ndarray,
    max_iterations: int,
    hessian_inverse: np.ndarray | None = None,
    callback: Callable[[int, float, np.ndarray], None] | None = None,
) -> QuasiNewtonResult:
    """Full-memory SSBroyden1 with a strong-Wolfe line search."""

    cached = _CachedObjective(objective)
    x = np.asarray(x0, dtype=np.float64).copy()
    hessian = (
        np.eye(len(x), dtype=np.float64)
        if hessian_inverse is None
        else np.asarray(hessian_inverse, dtype=np.float64).copy()
    )
    value, gradient = cached.value_and_grad(x)
    failures = 0

    completed = 0
    for iteration in range(1, max_iterations + 1):
        direction = -(hessian @ gradient)
        if not np.all(np.isfinite(direction)) or float(direction @ gradient) >= 0.0:
            hessian = np.eye(len(x), dtype=np.float64)
            direction = -gradient

        search = line_search(
            cached.fun,
            cached.grad,
            x,
            direction,
            gfk=gradient,
            old_fval=value,
            c1=1e-4,
            c2=0.9,
            maxiter=30,
        )
        alpha = search[0]
        if alpha is None or not np.isfinite(alpha):
            failures += 1
            alpha = 1.0
            directional_derivative = float(gradient @ direction)
            for _ in range(60):
                candidate_value = cached.fun(x + alpha * direction)
                if np.isfinite(candidate_value) and candidate_value <= value + 1e-4 * alpha * directional_derivative:
                    break
                alpha *= 0.5
            else:
                hessian = np.eye(len(x), dtype=np.float64)
                break

        step = float(alpha) * direction
        new_x = x + step
        new_value, new_gradient = cached.value_and_grad(new_x)
        delta_gradient = new_gradient - gradient
        hessian = _ssbroyden1_update(hessian, step, delta_gradient, gradient, float(alpha))
        x, value, gradient = new_x, new_value, new_gradient
        completed = iteration
        if callback is not None:
            callback(iteration, value, gradient)

    return QuasiNewtonResult(x, value, gradient, hessian, completed, failures)
