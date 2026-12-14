"""covbat.py — CovBat: ComBat, then the batch differences in covariance that ComBat leaves behind.

ComBat (`harmonize.combat`) gives every feature the same mean and variance in every batch. It does not change how
features vary together, and a classifier can still tell batches apart from that. CovBat (Chen 2022,
doi:10.1002/hbm.25688) adds one step:

1. ComBat, with the protected covariates.
2. Principal components of ComBat's residuals (harmonised value minus grand mean and covariate effects), each
   feature centred and scaled, on all fitted rows.
3. For the leading components (enough to hold `percent_var` of the variance), every batch's scores get the pooled
   mean and variance: a ComBat of the scores with no covariates.
4. The residuals are rebuilt from the adjusted scores, and the grand mean and covariate effects are added back.

    out, model = covbat(frame, features, "site", ["age", "sex"], label="saa")      # inference
    train_h, model = covbat(train, features, "site", ["age", "sex"])                # prediction, in-fold
    test_h = covbat_apply(model, test)

The fit follows the authors' implementation (github.com/andy1764/CovBat_Harmonization; the R defaults: 95 % of
the variance, no empirical Bayes on the scores, components counted without rounding). `covbat_apply` is PIE's own:
the reference fits the components and the score step on every row it is given and has no transform for new rows.
Here a new row is harmonised with the fitted ComBat model, projected on the fitted components and adjusted with
its batch's fitted score mean and variance.

Each batch's score mean and variance is estimated per component from that batch's rows alone (unless
`score_eb=True`), so small batches give noisy estimates. The two modes of `harmonize` apply unchanged: protecting
`label` is inference mode, and such a model cannot be applied to new rows.

Status: checked on simulated data only (tests/test_covbat.py). Not validated on real data.
"""
import numpy as np
import patsy

from . import harmonize as h


def _fitted(cm, df):
    """Grand mean plus the fitted effect of the protected covariates, per row and feature (as ComBat adds back)."""
    clipped = df.assign(**{c: df[c].clip(lo, hi) for c, (lo, hi) in cm["ranges"].items()})
    return cm["grand"] + np.asarray(patsy.build_design_matrices([cm["design"]], clipped, NA_action="raise")[0])[:, 1:] @ cm["beta"]


def _eb_scores(z, g_hat, d_hat, conv=1e-4):
    """ComBat's parametric empirical Bayes for one batch, pooled over components, with the prior mean of the shifts
    fixed at 0. ComBat's own prior mean is the average shift over features; over components that average depends on
    each component's sign, which is arbitrary, so the reference's `score.eb` changes with the sign convention."""
    n = len(z)
    t2 = (g_hat ** 2).mean()
    m, s2 = d_hat.mean(), d_hat.var(ddof=1)
    a, b = (2 * s2 + m ** 2) / s2, (m * s2 + m ** 3) / s2
    g_old, d_old = g_hat, d_hat
    while True:
        g = t2 * n * g_hat / (t2 * n + d_old)
        d = (0.5 * ((z - g) ** 2).sum(0) + b) / (n / 2 + a - 1)
        change = max(np.abs(g - g_old).max(), (np.abs(d - d_old) / d_old).max())
        g_old, d_old = g, d
        if change <= conv:
            return g, d


def _adjust(model, df, harmonised):
    """The score step on ComBat-harmonised rows: only the leading components' part of each residual changes."""
    fit = _fitted(model["combat"], df)
    _, idx = h._batches(df, model["batch"], model["levels"])
    x = (h._values(harmonised, model["features"]) - fit - model["center"]) / model["scale"]
    scores = x @ model["components"].T
    sd = np.sqrt(model["score_var"])
    z = (scores - model["score_grand"]) / sd
    new = (z - model["score_gamma"][idx]) / np.sqrt(model["score_delta"][idx]) * sd + model["score_grand"]
    out = harmonised.copy()
    out[model["features"]] = (x + (new - scores) @ model["components"]) * model["scale"] + model["center"] + fit
    return out


def covbat(df, features, batch, covariates=(), nonlinear=("age",), label=None, eb=True, spline_df=4, min_per_class=5,
           percent_var=0.95, n_pc=None, score_eb=False):
    """CovBat. The first eight arguments are `harmonize.combat`'s and go to it unchanged.

    `percent_var`: the leading components that together hold more than this share of the variance of ComBat's
    residuals are adjusted; `n_pc` sets their number directly (0: none, which is ComBat). `score_eb=True` shrinks
    each batch's score variances towards their average over components and its score means towards 0 (empirical
    Bayes, as ComBat does over features; not the reference's `score.eb`, whose result depends on the arbitrary sign
    of each component); the default, as in the reference, is no shrinkage. Returns `(copy of df with harmonised features, model)`;
    `model["n_pc"]` is the number of components adjusted and `model["explained"]` every component's variance share.
    """
    features = list(features)
    harmonised, cm = h.combat(df, features, batch, covariates, nonlinear, label, eb, spline_df, min_per_class)
    resid = h._values(harmonised, features) - _fitted(cm, df)
    center, scale = resid.mean(0), resid.std(0)
    x = (resid - center) / scale
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    explained = s ** 2 / (s ** 2).sum()
    above = np.cumsum(explained) > percent_var
    k = min(int(n_pc), len(s)) if n_pc is not None else int(np.argmax(above)) + 1 if above.any() else len(s)
    scores = x @ vt[:k].T
    levels, idx = h._batches(df, batch)
    n_i = np.bincount(idx)
    means = np.array([scores[idx == i].mean(0) for i in range(len(levels))])
    grand = n_i / len(scores) @ means
    var = ((scores - means[idx]) ** 2).mean(0)                # pooled within-batch variance, divisor n as in ComBat
    z = (scores - grand) / np.sqrt(var)
    gamma = np.array([z[idx == i].mean(0) for i in range(len(levels))])
    delta = np.array([z[idx == i].var(0, ddof=1) for i in range(len(levels))])
    if score_eb and k > 1:
        gamma, delta = map(np.array, zip(*[_eb_scores(z[idx == i], gamma[i], delta[i]) for i in range(len(levels))]))
    model = {"combat": cm, "features": features, "batch": batch, "levels": levels, "label": label, "center": center,
             "scale": scale, "components": vt[:k], "n_pc": k, "explained": explained, "score_grand": grand,
             "score_var": var, "score_gamma": gamma, "score_delta": delta}
    return _adjust(model, df, harmonised), model


def covbat_apply(model, df):
    """Harmonise new rows with a model from `covbat` (prediction mode: fit on the training fold, apply to the
    held-out fold). Their covariates are needed, their outcome is not. Unseen batches are an error."""
    return _adjust(model, df, h.combat_apply(model["combat"], df))
