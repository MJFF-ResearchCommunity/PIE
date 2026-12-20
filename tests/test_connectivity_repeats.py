"""Checks for native axes, the four- and eight-frame paths, and paired ICC."""
import math

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from pie.imaging.cifti_rounding import eight_frame_pearson, prefix_consistency, vector_correlations
from pie.imaging.connectivity_repeats import matched_networks, read_parcels, run_averaging


def _one_edge(x, y, width, prefix):
    def components(z):
        raw = list(map(np.float32, z))
        mean = np.float32(math.fsum(raw)/len(z))
        row = [u - mean for u in raw]
        return row, np.float32(math.sqrt(math.fsum(u*u for u in row)))
    a, norm_a = components(x)
    b, norm_b = components(y)
    stop = len(x) - len(x) % width
    dot = math.fsum(float(u)*float(v) if prefix <= i < stop else float(u*v)
                    for i, (u, v) in enumerate(zip(a, b)))
    return np.float32(np.clip(dot / float(norm_a*norm_b), -1., 1.))


@pytest.mark.parametrize("n", [4, 7, 8, 9, 14, 15, 16, 21, 50, 107])
def test_product_precision_and_finite_mask(n):
    x = np.random.default_rng(7).normal(size=(n, 9))
    x[:, -1] = np.nan
    before = x.copy()
    zero, four = vector_correlations(x)
    eight = eight_frame_pearson(x)
    for width, prefix, result in ((4, 0, zero), (4, 4, four), (8, 0, eight)):
        assert result.dtype == np.float32
        assert np.isnan(result[-1]).all()
        np.testing.assert_array_equal(result.T, result)
        for j in range(8):
            for i in range(j):
                assert result[i, j] == _one_edge(x[:, i], x[:, j], width, prefix)
    np.testing.assert_array_equal(x, before)


@pytest.mark.parametrize("fn", [vector_correlations, eight_frame_pearson])
def test_arithmetic_rejects_partial_gaps_and_constant_series(fn):
    a = np.arange(21.).reshape(7, 3)
    a[0, 0] = np.nan
    with pytest.raises(ValueError):
        fn(a)
    a[:, 0] = 1
    with pytest.raises(ValueError):
        fn(a)


def test_shared_row_offset_is_a_constraint_on_the_whole_matrix():
    zero = np.eye(3)
    four = .3 + .7 * np.eye(3)
    ref = four.copy()
    assert prefix_consistency(zero, four, ref)["compatible"]
    ref[0, 2] = ref[2, 0] = 0
    result = prefix_consistency(zero, four, ref)
    assert result["conflicts"] == 1 and result["neither"] == 0
    assert not result["compatible"]
    ref[0, 2] = ref[2, 0] = .5
    assert prefix_consistency(zero, four, ref)["neither"] == 1


def test_parcel_order_is_verified_on_both_axes(tmp_path):
    def parcels(names):
        return nib.cifti2.ParcelsAxis(names, [np.empty((0, 3), dtype=int)]*3, [{}, {}, {}])
    meta = pd.DataFrame(dict(index=[1, 2, 3], label=["A", "B", "C"],
                             label_7network=["Net_A", None, None]))
    series = nib.cifti2.SeriesAxis(0, 1, 5)
    row = parcels(["C", "Net_A", "B"])
    col = parcels(["B", "C", "Net_A"])
    path = tmp_path / "p.pconn.nii"
    values = np.eye(3)[:, [2, 0, 1]]
    nib.save(nib.Cifti2Image(values, (row, col)), path)
    np.testing.assert_array_equal(read_parcels(path, meta), np.eye(3))
    bad = meta.copy()
    bad.loc[0, "label_7network"] = "B"
    with pytest.raises(ValueError):
        read_parcels(path, bad)
    ts = tmp_path / "p.ptseries.nii"
    a = np.arange(15., dtype=float).reshape(5, 3)
    nib.save(nib.Cifti2Image(a, (series, row)), ts)
    np.testing.assert_array_equal(read_parcels(ts, meta, series=True), a[:, [1, 2, 0]])
    with pytest.raises(ValueError):
        read_parcels(ts, meta)


def test_shared_edges_before_network_reduction():
    x = np.stack([np.eye(4)]*4)
    x[:, 0, 2] = x[:, 2, 0] = .9
    x[0, 0, 2] = x[0, 2, 0] = np.nan
    result, keys, n = matched_networks(x, ["x", "x", "y", "y"])
    assert len(keys) == 3 and n == 5
    np.testing.assert_array_equal(result, 0.)
    x[2, 0, 1] = x[2, 1, 0] = np.nan
    with pytest.raises(ValueError):
        matched_networks(x, ["x", "x", "y", "y"])


def test_icc_and_paired_bootstrap_preserve_people():
    from scripts.analyse_fmri_validation import _icc31
    x = np.random.default_rng(31).normal(size=(14, 2, 2, 5))
    a = run_averaging(x)
    assert a == run_averaging(x)
    mean = x.mean(axis=2)
    np.testing.assert_allclose(a["average"]["coefficients"], _icc31(mean[:, 0], mean[:, 1]))
    assert a["gain"]["median"] == pytest.approx(a["average"]["median"]-a["first"]["median"])
    x[:, :, 1] = x[:, :, 0]
    identical = run_averaging(x)
    assert identical["gain"]["ci"] == [0., 0.] and not identical["passed"]
    with pytest.raises(ValueError):
        run_averaging(x[:2])
    with pytest.raises(ValueError):
        run_averaging(x*0)
