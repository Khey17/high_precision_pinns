import numpy as np

from high_precision_pinns.optim import _ssbroyden1_update, ssbroyden1


def test_ssbroyden_converges_on_quadratic() -> None:
    matrix = np.diag([1.0, 4.0, 20.0])
    target = np.array([1.0, -2.0, 0.5])

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        error = x - target
        return 0.5 * float(error @ matrix @ error), matrix @ error

    result = ssbroyden1(objective, np.zeros(3), max_iterations=15)
    np.testing.assert_allclose(result.x, target, atol=1e-9)
    assert result.fun < 1e-18


def test_ssbroyden_keeps_curvature_information_for_small_steps() -> None:
    hessian_inverse = np.diag([0.5, 2.0, 0.75])
    step = np.array([0.3, 0.2, -0.1])
    delta_grad = np.diag([1.5, 4.0, 2.0]) @ step
    old_grad = -np.linalg.solve(hessian_inverse, step)

    normal = _ssbroyden1_update(hessian_inverse, step, delta_grad, old_grad, 1.0)
    small = _ssbroyden1_update(
        hessian_inverse, step * 1e-10, delta_grad * 1e-10, old_grad * 1e-10, 1.0
    )

    np.testing.assert_allclose(small, normal, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(small @ delta_grad, step, atol=1e-13, rtol=1e-13)
