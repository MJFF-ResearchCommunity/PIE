"""Outcome-free free-water checks for a proposed diffusion acquisition.

Run in a single fitting thread, as required by fit_multishell_checked.
Signals are simulated, with no use of image intensities or diagnostic labels.
"""
import numpy as np

from .freewater_qc import fit_multishell_checked


def recovery_check(bvals, bvecs, *, fractions, tensor, snr, repeats, seed, keep=None, constrained=False):
    """Test a fixed set of gradients against a known tissue and water mixture.

    bvals are in s/mm², bvecs have shape (3, n), and the symmetric positive
    definite tissue tensor is in mm²/s. Use snr=None for noiseless samples.
    Otherwise snr is the unweighted signal divided by the standard deviation
    of each complex noise component. This is a Rician approximation.

    A boolean keep mask subsamples the same simulated data when the seed,
    acquisition and other arguments are held fixed. The production fitter
    imposes its own b-value ceiling. Invalid solutions stay in the counts.
    Repeats are synthetic noise draws, never independent patients.
    """
    b = np.asarray(bvals, dtype=float)
    v = np.asarray(bvecs, dtype=float)
    t = np.asarray(tensor, dtype=float)
    f = np.asarray(fractions, dtype=float)
    if (b.ndim != 1 or not b.size or v.shape != (3, b.size) or not np.isfinite(v).all()
            or not np.isfinite(b).all() or (b < 0).any()
            or not np.allclose(np.linalg.norm(v[:, b > 0], axis=0), 1, atol=.01)):
        raise ValueError("Expected finite b-values and 3 x N gradient directions")
    if (t.shape != (3, 3) or not np.isfinite(t).all() or not np.allclose(t, t.T, atol=1e-12, rtol=0)
            or np.linalg.eigvalsh(t).min() <= 0):
        raise ValueError("Expected a symmetric positive definite tissue tensor")
    if (f.ndim != 1 or not f.size or not np.isfinite(f).all() or (f < 0).any() or (f > 1).any()
            or not isinstance(repeats, (int, np.integer)) or isinstance(repeats, bool) or repeats < 1
            or (snr is not None and (not np.isfinite(snr) or snr <= 0))):
        raise ValueError("Invalid fractions, noise or repeat count")
    subset = np.ones(b.shape, dtype=bool) if keep is None else np.asarray(keep)
    if subset.dtype.kind != "b" or subset.shape != b.shape or not (b[subset] == 0).any():
        raise ValueError("Need a boolean acquisition mask retaining a true b=0")
    tissue = np.exp(-b * np.einsum("in,ij,jn->n", v, t, v))
    water = np.exp(-b * .003)
    truth = np.repeat(f, repeats)[:, None]
    signal = 1000. * ((1 - truth) * tissue + truth * water)
    if snr is not None:
        rng = np.random.default_rng(seed)
        real, imag = rng.normal(0., 1000. / snr, (2, *signal.shape))
        signal = np.hypot(signal + real, imag)
    result = fit_multishell_checked(signal[:, subset], b[subset], v[:, subset], constrained=constrained)
    physical = result["physical"].reshape(f.size, repeats)
    estimates = result["f"].reshape(f.size, repeats)
    rows = []
    for actual, ok, found in zip(f, physical, estimates):
        delta = found[ok] - actual
        rows.append(dict(truth=float(actual), total=int(repeats), accepted=int(ok.sum()),
                         mean_bias=float(delta.mean()) if delta.size else None,
                         mean_absolute_error=float(np.abs(delta).mean()) if delta.size else None))
    return dict(shells=result["shells"], by_fraction=rows)
