"""Check the native bias fit and two successive spline-grid changes."""

import nibabel as nib
import numpy as np
import pytest

import fnit.fnirt.registration as reg


def test_bias_initialization_from_native_unit_volume(monkeypatch):
    # The cubic basis does not sum to one at all edges on this grid.
    data = np.ones((91, 109, 91), dtype=np.float32)
    image = nib.Nifti1Image(data, np.diag([-2.0, 2.0, 2.0, 1.0]))

    def axis_coefficients(n, m):
        def design(size, spacing, count=None):
            if count is None:
                count = int(np.ceil((size + 1) / spacing)) + 2
            x = np.arange(size)[:, None] / spacing
            d = np.abs(x - (np.arange(count) - 1))
            return np.where(d <= 1, 2/3 - d*d + 0.5*d**3, np.maximum(2-d, 0)**3 / 6)
        a = design(n, 24)
        endpoints = np.zeros((2, a.shape[1]))
        endpoints[0, [0, 1, -1]] = (2, -1, -1)
        endpoints[1, [0, -2, -1]] = (-1, -1, 2)
        coef = np.linalg.solve(a.T @ a + (0.005**2) * endpoints.T @ endpoints, a.sum(axis=0))
        # First change voxel size with spacing fixed at 24, then use spacing 6.
        for old, new in ((6, 24), (24, 6)):
            a = design(m, new)
            coef = np.linalg.pinv(a.T @ a) @ (a.T @ design(m, old, len(coef))) @ coef
        return coef

    class Captured(Exception):
        pass

    def inspect_initial(self, coefficients, polynomial, bias_coefficients, **kwargs):
        x = axis_coefficients(91, 24)
        y = axis_coefficients(109, 28)
        expected = np.einsum("i,j,k->ijk", x, y, x)
        np.testing.assert_allclose(bias_coefficients[0].numpy(), expected, atol=1e-8, rtol=0)
        raise Captured

    monkeypatch.setattr(reg._JointT1System, "evaluate", inspect_initial)
    with pytest.raises(Captured):
        reg.TorchFNIRT(config="t1", device="cpu")(image, image, np.eye(4))
