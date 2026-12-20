"""Precision, matching and failure behavior of the opt-in CIFTI audit."""
import math

import numpy as np
import pytest

from pie.imaging.cifti_correlation import aligned_cifti, audit_cifti, cifti_pearson, compare_edges


def _scalar(a, b, mode):
    # Reconstruct one edge independently with one operation at a time.
    def center(series):
        v = list(map(np.float32, series))
        mean = np.float32(math.fsum(v) / len(v))
        x = [np.float32(z - mean) for z in v]
        norm = np.float32(math.sqrt(math.fsum(z * z for z in x)))
        return x, norm

    x, nx = center(a)
    y, ny = center(b)
    cut = {"single": 0, "promoted": len(a), "block4": len(a) // 4 * 4}[mode]
    result = math.fsum(float(u) * float(v) if i < cut else float(u * v)
                       for i, (u, v) in enumerate(zip(x, y)))
    return np.float32(np.clip(result / float(nx * ny), -1, 1))


@pytest.mark.parametrize("mode", ("single", "promoted", "block4"))
@pytest.mark.parametrize("frames", (3, 8, 9, 10, 11))
def test_correlation_storage_rounding(mode, frames):
    a = np.random.default_rng(201).normal(size=(frames, 14))
    a[:, -1] = np.nan
    saved = a.copy()
    matrix = cifti_pearson(a, products=mode)
    assert matrix.dtype == np.float32
    assert np.isnan(matrix[-1]).all()
    np.testing.assert_array_equal(matrix, matrix.T)
    np.testing.assert_array_equal(a, saved)
    for j in range(13):
        for i in range(j):
            assert matrix[i, j] == _scalar(a[:, i], a[:, j], mode)


def test_high_correlation_one_step_can_fail_after_fisher_transform():
    k = np.float32(.9756811261177063)
    step = np.nextafter(k, np.float32(1.))
    for sign in (-1, 1):
        ref = np.array([[1., sign * k], [sign * k, 1.]])
        est = np.array([[1., sign * step], [sign * step, 1.]])
        result = compare_edges(est, ref)
        assert not result["passed"] and result["outside"] == 1
        assert result["max_r"] == np.spacing(k)
        assert result["max_z"] > 1e-6
    assert compare_edges(ref, ref)["passed"]


def test_invalid_matrices_fail_closed():
    valid = np.eye(3)
    other = valid.copy()
    other[0, :] = other[:, 0] = np.nan
    result = compare_edges(valid, other)
    assert not result["mask"] and not result["passed"] and result["edges"] == 1
    assert not compare_edges([[1]], [[1]])["passed"]
    with pytest.raises(ValueError):
        compare_edges(np.eye(2), valid)
    with pytest.raises(ValueError):
        compare_edges([[1., .1], [.2, 1.]], np.eye(2))
    with pytest.raises(ValueError):
        compare_edges(valid * 2, valid)


@pytest.mark.parametrize("bad", (np.nan, np.inf, 1e52))
def test_series_checks(bad):
    a = np.arange(12.).reshape(4, 3)
    with pytest.raises(ValueError):
        cifti_pearson(a, products="auto")
    with pytest.raises(ValueError):
        cifti_pearson(a[:2], products="single")
    a[0, 0] = bad
    with pytest.raises(ValueError):
        cifti_pearson(a, products="promoted")
    a[:, 0] = 1. + np.arange(4) * 1e-10
    with pytest.raises(ValueError, match="Constant"):
        cifti_pearson(a, products="block4")


def test_reference_order_and_duplicate_rejection(tmp_path):
    ts, ref, meta = [tmp_path / x for x in ("series", "matrix", "atlas")]
    ts.write_text("b\ta\n3\t1\n2\t2\n1\t3\n")
    ref.write_text("Node\tb\ta\na\t-1\t1\nb\t1\t-1\n")
    meta.write_text("index\tlabel\tnetwork_label\n2\tb\tB\n1\ta\tA\n")
    stats, z, means = audit_cifti(ts, ref, meta, products="promoted")
    assert stats["candidate"]["passed"]
    assert means["A__B"] == pytest.approx(z[0])
    assert z[0] == pytest.approx(-np.arctanh(1 - 1e-7))
    ref.write_text("Node\tb\ta\na\t-1\t1\na\t1\t-1\n")
    with pytest.raises(ValueError, match="label"):
        aligned_cifti(ts, ref, meta)
    ts.write_text("b\tb\n3\t1\n2\t2\n1\t3\n")
    with pytest.raises(ValueError, match="duplicate"):
        aligned_cifti(ts, ref, meta)
