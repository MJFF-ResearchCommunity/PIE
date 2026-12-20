import numpy as np
import pytest

from pie.imaging.motion_challenge import acquisition_spread, edge_spread, translate_lines
from pie.imaging.motion_calibration import slice_motion_features


@pytest.fixture
def image():
    y, x = np.mgrid[-1:1:129j, -1:1:118j]
    return np.exp(-2 * x*x - 3 * y*y) * (2 + np.sin(x*16) * np.cos(y*13))


@pytest.mark.parametrize("axis", [0, 1])
def test_identity_and_constant_translation(image, axis):
    shape = (image.shape[axis], 2)
    original = image.copy()
    moved = translate_lines(image, (.5, 1.), np.zeros(shape), phase_axis=axis)
    np.testing.assert_array_equal(moved, original)
    assert not np.shares_memory(image, moved)
    moved = translate_lines(image, (.5, 1.), np.tile([1.5, -2.], (shape[0], 1)), phase_axis=axis)
    np.testing.assert_allclose(moved, np.roll(original, (3, -2), axis=(0, 1)), atol=1.e-12)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("axis", [0, 1])
def test_independent_spatial_construction(image, axis):
    # Independently construct a mixture by splicing transformed translated images.
    block = slice(22, 73)
    steps = np.zeros((image.shape[axis], 2))
    steps[block] = [-1., .75]
    moved = translate_lines(image, (.5, .75), steps, phase_axis=axis)
    k0 = np.fft.fftshift(np.fft.fft2(image))
    k1 = np.fft.fftshift(np.fft.fft2(np.roll(image, (-2, 1), axis=(0, 1))))
    np.moveaxis(k0, axis, 0)[block] = np.moveaxis(k1, axis, 0)[block]
    expected = np.abs(np.fft.ifft2(np.fft.ifftshift(k0)))
    np.testing.assert_allclose(moved, expected, atol=1.e-12)
    assert np.linalg.norm(moved) == pytest.approx(np.linalg.norm(image))
    assert not np.allclose(image, moved)


@pytest.mark.parametrize("axis,steps", [(True, np.zeros((118, 2))), (-1, []),
                                        (0, np.zeros((118, 2))), (1, np.full((118, 2), np.nan)),
                                        (0, np.full((129, 2), 70.))])
def test_reject_invalid_trajectories(image, axis, steps):
    with pytest.raises(ValueError):
        translate_lines(image, (1, 1), steps, phase_axis=axis)


def test_symmetries_and_frozen_comparator(image):
    import nibabel as nib

    base = edge_spread(image, (.5, .75))
    for other in (edge_spread(10*image.T, (.75, .5)), edge_spread(image[::-1], (.5, .75))):
        assert base.local == pytest.approx(other.local, abs=1.e-9)
        assert base.global_native == pytest.approx(other.global_native, abs=1.e-9)
    old, _ = slice_motion_features(nib.Nifti1Image(image, np.diag([.5, .75, 1., 1.])))
    assert base.global_native == pytest.approx(-old["concentration"], abs=1.e-7)
    assert base.local < 0 and base.global_native < 0


def test_patient_aggregation(image):
    data = [image, image**2, image**3]
    score = acquisition_spread(reversed(data), (1, 1))
    assert score.local == np.median([edge_spread(i, (1, 1)).local for i in data])
    for bad in ([], [image, image.astype(float)], [image, image.T]):
        with pytest.raises(ValueError):
            acquisition_spread(bad, (1, 1))


@pytest.mark.parametrize("bad", [np.ones((64, 64)), np.zeros((88, 84, 2)),
                                 np.full((52, 57), np.nan), -np.ones((32, 32))])
def test_reject_invalid_scan(bad):
    with pytest.raises(ValueError):
        edge_spread(bad, (.5, .5))
