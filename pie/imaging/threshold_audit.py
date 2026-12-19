"""Post-evaluation diagnostics for a fixed higher-is-worse MRI review score."""
import numpy as np


def empirical_review_limits(reference, affected, *, sensitivity=.80, specificity=.90):
    """Return optimistic in-sample limits at fixed error budgets, never a cutoff.

    Examine every achievable binary classification using a common increasing
    threshold. Equal scores must be classified alike. This calculation uses
    the labels, so it does not validate or train a decision rule. Supply one
    score per acquisition and evaluate distinct protocols separately.
    """
    if not (0 < sensitivity <= 1 and 0 < specificity <= 1):
        raise ValueError("Both targets must be in (0, 1]")
    ref = np.asarray(reference, dtype=float)
    cases = np.asarray(affected, dtype=float)
    if (ref.ndim != 1 or cases.ndim != 1 or not ref.size or not cases.size or
            not np.isfinite(ref).all() or not np.isfinite(cases).all()):
        raise ValueError("Need two nonempty vectors of finite scores")
    # Sweep whole tie blocks, including both constant classification rules.
    scores, inverse = np.unique(np.r_[ref, cases], return_inverse=True)
    hits = np.bincount(inverse[len(ref):], minlength=len(scores))
    clear = np.bincount(inverse[:len(ref)], minlength=len(scores))
    tp = len(cases) - np.r_[0, np.cumsum(hits)]
    tn = np.r_[0, np.cumsum(clear)]
    sens_ok = tp / len(cases) >= sensitivity
    spec_ok = tn / len(ref) >= specificity
    return dict(reference=int(len(ref)), affected=int(len(cases)),
                target_sensitivity=float(sensitivity), target_specificity=float(specificity),
                most_detected_at_specificity=int(tp[spec_ok].max()),
                most_cleared_at_sensitivity=int(tn[sens_ok].max()),
                jointly_attainable=bool((sens_ok & spec_ok).any()))
