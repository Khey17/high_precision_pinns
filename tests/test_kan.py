import numpy as np
import torch
from scipy.interpolate import BSpline

from high_precision_pinns.kan import SplineKANLayer


def test_kan_basis_matches_cubic_spline_and_its_first_two_derivatives() -> None:
    layer = SplineKANLayer(1, 1).double()
    with torch.no_grad():
        layer.base_weight.zero_()
        layer.spline_weight.zero_()
        layer.spline_weight[0, 0, 3] = 1.0

    points = np.array([-1.1, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 1.1])
    inputs = torch.from_numpy(points).reshape(-1, 1).requires_grad_()
    reference = BSpline.basis_element(np.linspace(-1.0, 1.0, 5), extrapolate=False)
    actual = layer(inputs)
    for order in range(3):
        expected = np.nan_to_num(reference(points, nu=order))
        np.testing.assert_allclose(actual.detach().numpy().ravel(), expected, atol=1e-13)
        if order < 2:
            actual = torch.autograd.grad(actual.sum(), inputs, create_graph=True)[0]
