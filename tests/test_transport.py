from __future__ import annotations

import numpy as np

from matcascade.transport import multi_origin_msd, nernst_einstein_from_msd_slope, unwrap_positions


def test_periodic_unwrap() -> None:
    cells = np.repeat(np.eye(3)[None, :, :] * 10.0, 3, axis=0)
    wrapped = np.array([[[9.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], [[3.0, 0.0, 0.0]]])
    unwrapped = unwrap_positions(wrapped, cells)
    assert np.allclose(unwrapped[:, 0, 0], [9.0, 11.0, 13.0])


def test_multi_origin_msd_for_uniform_motion() -> None:
    positions = np.array([[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]])
    assert np.allclose(multi_origin_msd(positions, [0]), [1.0, 4.0])


def test_nernst_einstein_units_are_positive() -> None:
    result = nernst_einstein_from_msd_slope(0.6, n_mobile=10, volume_A3=1000.0, temperature_K=300.0)
    assert np.isclose(result["diffusion_A2_per_ps"], 0.1)
    assert result["conductivity_mS_per_cm"] > 0
