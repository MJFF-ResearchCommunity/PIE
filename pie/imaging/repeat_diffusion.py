"""Research-only repeat acquisition checks. Clinical gradient rules are unchanged."""
import numpy as np

from .diffusion_panel import shell_tensor
from .diffusion_repeats import check_gradients, freewater_summary, posterior_samples


def repeat_gradients(shape, bvals, bvecs, *, nominal=False):
    """Handle nominal b0s explicitly, keeping a count of every affected volume.

    Some vendors encode b=5 rather than unweighted scans. This is an
    approximation only for protocols with known acquisition metadata.
    """
    b, v = np.array(bvals, float, copy=True), np.array(bvecs, float, copy=True)
    if not isinstance(nominal, bool) or b.ndim != 1 or v.shape != (3, len(b)):
        raise ValueError("Invalid gradient dimensions or baseline option")
    if not np.isfinite(v).all() or not np.isfinite(b).all() or np.any(b < 0):
        raise ValueError("Invalid numeric gradients")
    changed = 0
    if nominal:
        if np.any((b > 5) & (b <= 50)):
            raise ValueError("Ambiguous low-weighting volumes")
        baseline = b <= 5
        lengths = np.linalg.norm(v[:, baseline], axis=0)
        if np.any((lengths > .01) & (np.abs(lengths - 1) > .01)):
            raise ValueError("Unexpected baseline direction")
        changed = int(np.count_nonzero((b[baseline] > 0) | (lengths > 0)))
        b[baseline], v[:, baseline] = 0., 0.
    check_gradients(shape, b, v)
    return b, v, changed


def measure_repeat(image, bvals, bvecs, *, template, template_mask, nominal=False, water=False):
    """Place each acquisition independently and preserve bilateral missingness."""
    try:
        check_gradients(image.shape, bvals, bvecs)
        strict = True
    except ValueError:
        strict = False
    b, v, changed = repeat_gradients(image.shape, bvals, bvecs, nominal=nominal)
    qc, samples = posterior_samples(image, b, v, template=template, template_mask=template_mask)
    result = dict(strict=strict, changed=changed, placement=qc["issue"], dice=qc["dice"],
                  fa=None, md=None, water=None)
    if samples is not None:
        y, b, v, sides, _ = samples
        result.update(shell_tensor(y, b, v, sides, selection="nearest"))
        if water:
            fw = freewater_summary(y, b, v, sides, diagnostics=True)
            result.update(water=fw["mean"], counts=fw["counts"])
    return result


def paired_error(pairs, *, scale, limits, seed=20261220):
    """Summarize paired observations including the planned denominator.

    Intervals are conditional on availability. A missing pair always fails the
    complete-panel decision, even if the evaluable estimates meet the limits.
    """
    x = np.asarray(pairs, float)
    if (x.ndim != 2 or x.shape[1] != 2 or len(x) < 2 or np.isinf(x).any()
            or np.any(x < 0) or scale not in ("fraction", "relative", "points")
            or len(limits) != 2 or not np.isfinite(limits).all() or min(limits) < 0):
        raise ValueError("Invalid paired data or error limits")
    ok = np.isfinite(x).all(axis=1)
    if scale == "relative":
        ok &= x.sum(axis=1) > 0
    elif np.any(x > 1):
        raise ValueError("Values outside unit interval")
    out = dict(n=len(x), complete=int(ok.sum()), passed=False)
    if ok.sum() < 2:
        return out
    d = x[ok, 1] - x[ok, 0]
    if scale == "relative":
        d = 100 * d / x[ok].mean(axis=1)
    elif scale == "points":
        d *= 100
    median = np.median(np.abs(d))
    boot = np.random.default_rng(seed).choice(np.abs(d), size=(10000, len(d)))
    ci = np.percentile(np.median(boot, axis=1), [2.5, 97.5])
    loa = d.mean() + np.array([-1, 1]) * 1.96 * d.std(ddof=1)
    out.update(median=float(median), ci=ci.tolist(), bias=float(d.mean()), loa=loa.tolist(),
               passed=bool(ok.all() and median <= limits[0] and ci[1] <= limits[1]))
    return out
