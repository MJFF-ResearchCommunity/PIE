"""Regression tests for matched time support and participant-level reliability."""
import nibabel as nib
import numpy as np
import pytest

from pie.imaging.retained_connectivity import (
    consistency, cortical_series, motion_indices, paired_reliability, retained_rows, window_features,
)


def test_vertex_join_obeys_hemisphere_and_ignores_medial_wall():
    axis = nib.cifti2.BrainModelAxis.from_surface
    lh = axis([0, 1, 2], 3, "CortexLeft")
    rh = axis([0, 1], 3, "CortexRight")
    time = nib.cifti2.SeriesAxis(0, 2, 2)
    data = nib.Cifti2Image(np.array([[1, 3, 90, 8, 4], [4, 6, 90, 2, 0]], float),
                            header=(time, lh + rh))
    label = nib.cifti2.LabelAxis(["test"], [{i: (str(i), (1, 0, 0, 1)) for i in range(4)}])
    atlas = nib.Cifti2Image(np.array([[3, 2, 0, 1, 1]], np.int32),
                             header=(label, rh[::-1] + lh[::-1]))
    values, count = cortical_series(data, atlas, [1, 2, 3])
    np.testing.assert_array_equal(count, [2, 1, 1])
    np.testing.assert_array_equal(values, [[2, 8, 4], [5, 2, 0]])
    with pytest.raises(ValueError, match="Empty"):
        cortical_series(data, atlas, [4])
    with pytest.raises(ValueError, match="IDs"):
        cortical_series(data, atlas, [2, 2])


def test_dense_and_compact_masks_and_exact_window():
    data = np.random.default_rng(18).normal(size=(8, 4))
    data[2] = np.nan
    mask = np.ones(8)
    mask[2] = 0
    compact = np.delete(data, 2, axis=0)
    for x in (data, compact):
        np.testing.assert_array_equal(retained_rows(x, mask), compact)
    for bad in (mask[:-2], mask + .1, np.ones(8), np.zeros(8)):
        with pytest.raises(ValueError):
            retained_rows(data, bad)
    groups = ["a", "a", "b", "b"]
    expected = np.arctanh(np.corrcoef(compact[:6].T)[np.triu_indices(4, 1)])
    actual = window_features(compact, groups, tr=11., minutes=1.)
    np.testing.assert_allclose(actual, [expected[0], expected[1:-1].mean(), expected[-1]])
    with pytest.raises(ValueError, match="Too few"):
        window_features(compact, groups, tr=8., minutes=1.)
    with pytest.raises(ValueError, match="Incomplete"):
        window_features(compact, ["a", "a", "a", "b"])


def test_motion_comparison_excludes_missing_and_keeps_cutoff():
    fd = [np.nan, 0, .21, .2, .30, .125]
    observed, kept, sample = motion_indices(fd, 6, np.random.default_rng(33))
    np.testing.assert_array_equal(observed, [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(kept, [1, 3, 5])
    assert set(sample) <= set(observed) and len(sample) == len(kept) and np.all(np.diff(sample) > 0)
    np.testing.assert_array_equal(sample, motion_indices(fd, 6, np.random.default_rng(33))[2])
    for bad in (fd[:-1], [-1] + fd[1:], [np.inf] + fd[1:]):
        with pytest.raises(ValueError):
            motion_indices(bad, 6, np.random.default_rng(33))


def test_mixed_icc_and_paired_bootstrap():
    x = np.random.default_rng(42).normal(size=(8, 4, 3))
    for k in (2, 4):
        panel = x[:, :k]
        person = panel.mean(1, keepdims=True)
        residual = panel - person - panel.mean(0) + panel.mean((0, 1))
        msr = k * person[:, 0].var(axis=0, ddof=1)
        mse = (residual**2).sum((0, 1)) / (7 * (k - 1))
        expected = (msr - mse) / (msr + (k - 1) * mse)
        np.testing.assert_allclose(consistency(panel), expected)
        np.testing.assert_allclose(consistency(panel + np.arange(k)[None, :, None]), expected)
    report = paired_reliability({"a": x, "b": x.copy()}, [("a", "b")])
    assert report["valid_draws"] >= 9500
    assert report["metrics"]["a-b"] == {"median": 0., "ci": [0., 0.]}
    with pytest.raises(ValueError, match="Unestimable"):
        paired_reliability({"a": np.zeros_like(x)}, [])
