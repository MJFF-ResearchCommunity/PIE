"""Opt-in matched conventional DTI and free-water measurements for repeat studies.

All coordinates for spatial weights are native physical millimetres. No method
here corrects motion or aligns separate acquisitions. Use aligned series only
for the multi-run estimator. Defaults in the clinical and cohort paths are unchanged.
"""
import numpy as np
from scipy.spatial.distance import cdist

from .diffusion_repeats import bilateral_summary, check_gradients
from .dwi_tensor_qc import tensor_measurements


def _checked(signal, bvals, bvecs):
    y = np.asarray(signal, float)
    if y.ndim != 2 or not len(y):
        raise ValueError("Expected a voxel by measurement matrix")
    b, v = check_gradients((1, 1, 1, y.shape[1]), bvals, bvecs)
    return y, b, v


def shell_tensor(signal, bvals, bvecs, sides, *, selection="ceiling"):
    """Fit one shell with its true zeros. The optional nearest rule allows up to b=1500."""
    y, b, v = _checked(signal, bvals, bvecs)
    if selection == "ceiling":
        shells = np.rint(b / 100) * 100
        eligible = (b > 50) & (b <= 1050)
        if not eligible.any():
            raise ValueError("No conventional tensor shell")
        target = np.max(shells[eligible])
        use = (b == 0) | (eligible & (shells == target))
    elif selection == "nearest":
        from .dwi_correction import choose_tensor_acquisition
        _, use, target = choose_tensor_acquisition([{"path": "single_run", "bvals": b}])
        use &= (b == 0) | (b > 50)
    else:
        raise ValueError("Unknown shell selection")
    directions = v[:, use & (b > 0)].T
    fit = tensor_measurements(y[:, use], b[use], v[:, use])
    ok = fit["accepted"]
    rmse = fit["relative_rmse"][ok]
    return dict(shell=int(target), directions=len(directions), total=len(y), valid=int(ok.sum()),
                median_rmse=float(np.median(rmse)) if len(rmse) else None,
                fa=bilateral_summary(fit["fa"], ok, sides, upper=1.)["mean"],
                md=bilateral_summary(fit["md"], ok, sides)["mean"])


def normalized_signal(signal, bvals):
    """Normalize each voxel by its own true-zero mean. Do not repair invalid input."""
    y, b = np.asarray(signal, float), np.asarray(bvals, float)
    if (y.ndim != 2 or b.shape != (y.shape[1],) or not (b == 0).any()
            or not np.isfinite(b).all() or (b < 0).any()):
        raise ValueError("Missing or mismatched baseline")
    baseline = y[:, b == 0]
    valid = np.isfinite(baseline).all(axis=1) & (baseline > 0).all(axis=1)
    out = np.full_like(y, np.nan)
    out[valid] = y[valid] * (1000 / baseline[valid].mean(axis=1))[:, None]
    return out


def combined_design(signal, bvals, bvecs, ordered_runs):
    """Build a balanced gain scale on an already registered multi-session release.

    ordered_runs contains the independently obtained b-values of each source
    run in acquisition order. Use the released, rotated *output* b-vectors.
    """
    y, b, v = _checked(signal, bvals, bvecs)
    tables = [np.asarray(r, float) for r in ordered_runs]
    if (len(tables) < 2 or any(r.ndim != 1 or not np.any(r == 0) for r in tables)
            or not np.array_equal(np.concatenate(tables), b)):
        raise ValueError("Unverified run order or missing run-specific baseline")
    offset = 0
    runs = []
    for r in tables:
        section = y[:, offset:offset + len(r)]
        runs.append(normalized_signal(section, r))
        offset += len(r)
    use = (b == 0) | ((b >= 200) & (b <= 1800))
    return np.hstack(runs)[:, use], b[use], v[:, use]


def local_signal(signal, bvals, coordinates_mm, sides, *, sigma_mm=2.5):
    """Truncated Gaussian average within each posterior half, with no missing voxel replacement.

    Restrict to small regions. Returned signals retain original column order
    up to b=2050. Higher measurements are left out of the weighted averages.
    """
    y = normalized_signal(signal, bvals)
    xyz, hemi = np.asarray(coordinates_mm, float), np.asarray(sides)
    if (xyz.shape != (len(y), 3) or not np.isfinite(xyz).all() or hemi.shape != (len(y),)
            or not np.isin(hemi, (1, 2)).all() or not np.isfinite(sigma_mm) or sigma_mm <= 0):
        raise ValueError("Expected native millimetre coordinates and hemisphere assignments")
    use = np.asarray(bvals) <= 2050
    valid = np.isfinite(y[:, use]).all(axis=1) & (y[:, use] > 0).all(axis=1)
    out = np.full_like(y, np.nan)
    for side in (1, 2):
        idx = np.flatnonzero(valid & (hemi == side))
        for start in range(0, len(idx), 128):
            rows = idx[start:start + 128]
            dist = cdist(xyz[rows], xyz[idx]) / sigma_mm
            weights = np.where(dist <= 2. + 1e-12, np.exp(-.5 * dist**2), 0.)
            weights /= weights.sum(axis=1, keepdims=True)
            out[np.ix_(rows, use)] = weights @ y[np.ix_(idx, use)]
    return out
