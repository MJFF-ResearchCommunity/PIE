"""Integrity checks for physical sampling extensions and direct noise splits."""
import numpy as np
import pytest

from pie.imaging.coordinate_observations import LocalSeries, common_series
from pie.imaging.noise_reference import magnitude_reference, split_noise_reference
from pie.imaging.regional_signal import UnresolvedRegion


def test_physical_radius_and_repeated_center():
    shape = (11, 11, 9)
    grid = np.diag([2., 2., 2., 1.])
    xyz = np.indices(shape).reshape(3, -1).T*2.
    a = LocalSeries(shape, grid, xyz, np.ones(len(xyz)))
    core, other = common_series(a, a, radius_mm=10.)
    np.testing.assert_array_equal(core, other)
    np.testing.assert_array_equal(core, xyz[np.linalg.norm(xyz-a.center, axis=1) <= 10.])
    with pytest.raises(UnresolvedRegion):
        common_series(a, a, radius_mm=2.)
    with pytest.raises(ValueError):
        common_series(a, a, radius_mm=0.)


def test_reference_halves_have_no_signal_in_common():
    series = np.random.default_rng(65).rayleigh(3., (20, 20, 20, 6))
    previous = split_noise_reference(series)
    assert previous["even"] == magnitude_reference(series[..., [1, 3, 5]])[0]
    series[..., ::2] *= 17.
    updated = split_noise_reference(series)
    assert updated["even"] == previous["even"]
    assert updated["odd"] == pytest.approx(17.*previous["odd"])
    with pytest.raises(ValueError):
        split_noise_reference(series[..., :5])


def test_extension_requires_exact_native_samples_and_occupancies(monkeypatch):
    import nibabel as nib
    from types import SimpleNamespace

    from pie.imaging import extended_sampling as ext

    class Region:
        def design(self, idx, grid):
            return SimpleNamespace(base=np.tile([0., 0., 1.], (len(idx), 1))), None, None

    monkeypatch.setattr(ext, "posterior_map", lambda *args: Region())
    grid = np.eye(4)
    shape = (7, 7, 5)
    idx = np.indices(shape).reshape(3, -1).T+3
    values = np.random.default_rng(80).random((15, 15, 15, 5))
    image = nib.Nifti1Image(values, grid)
    sample = dict(indices0=idx, grid=grid, shape=image.shape[:3], patch=None,
                  source_grid=grid, to_source=grid)
    original = np.eye(4)
    original[:3, 3] = 3.
    take = np.array([True, False, True, True, True])
    block = LocalSeries(shape, original, values[tuple(idx.T)][:, take], np.ones(len(idx)))
    result = ext.extend_series(block, sample, 0, image, take)
    assert result.shape == (11, 11, 9)
    np.testing.assert_array_equal(block.center, result.center)
    with pytest.raises(ValueError, match="values changed"):
        ext.extend_series(block, sample, 0, image, take[::-1])
    wrong = LocalSeries(shape, original, block.data, np.zeros(len(idx)))
    with pytest.raises(ValueError, match="occupancies"):
        ext.extend_series(wrong, sample, 0, image, take)
