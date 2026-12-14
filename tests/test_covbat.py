"""CovBat on simulated data with known batch effects in covariance (no participant data)."""
import contextlib
import importlib.util
import io
import os

import numpy as np
import pandas as pd
import pytest

from pie.imaging import covbat as cb
from pie.imaging import harmonize as h

COV = ["age", "sex", "saa"]


def frame(seed=5, n=(300, 240, 200), p=16):
    """Three sites, a curved age effect, sex, a label effect, a shift per feature, and two groups of features (7 and
    4) that each share a factor whose strength differs by site: features of a group move together more in one site
    than in another. ComBat equalises each feature's variance and leaves that difference in place."""
    rng = np.random.default_rng(seed)
    site = np.repeat(["A", "B", "C"], n)
    df = pd.DataFrame({"site": site, "age": np.round(rng.uniform(50, 80, len(site)) * 4) / 4,
                       "sex": rng.choice(["F", "M"], len(site)), "saa": rng.integers(0, 2, len(site))})
    feats = [f"f{i}" for i in range(p)]
    load = np.zeros((2, p))
    load[0, :7], load[1, 7:11] = 1.0, 1.0
    strength = {"A": (1.0, 1.0), "B": (2.5, 0.4), "C": (0.4, 2.5)}
    noise = (rng.normal(size=(len(site), 2)) * np.array([strength[s] for s in site])) @ load + 0.6 * rng.normal(size=(len(site), p))
    shift = {"A": 0.0, "B": 1.5, "C": -1.0}
    truth = 0.004 * (df.age.to_numpy() - 50) ** 2 + 0.8 * df.saa.to_numpy() + 0.3 * (df.sex == "M").to_numpy()
    y = truth[:, None] + noise + np.array([shift[s] for s in site])[:, None] * (1 + 0.05 * np.arange(p))
    return df.join(pd.DataFrame(y, columns=feats)), feats


def reference(df, feats, percent_var=0.95):
    """The published algorithm put together from independent parts: neuroCombat for both ComBat steps and
    scikit-learn for the components, in the order of the authors' script (its defaults: no shrinkage of scores)."""
    from neuroCombat import neuroCombat
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    covars = df[["site", "age", "sex", "saa"]].assign(saa=df.saa.map({0: "neg", 1: "pos"}))
    with contextlib.redirect_stdout(io.StringIO()):
        first = neuroCombat(df[feats].to_numpy().T, covars, "site", categorical_cols=["sex", "saa"], continuous_cols=["age"])
    fit = (first["estimates"]["stand.mean"] + first["estimates"]["mod.mean"]).T
    scaler = StandardScaler()
    x = scaler.fit_transform(first["data"].T - fit)
    pca = PCA().fit(x)
    scores = pca.transform(x)
    k = int(np.argmax(np.cumsum(pca.explained_variance_ratio_) > percent_var)) + 1
    with contextlib.redirect_stdout(io.StringIO()):
        scores[:, :k] = neuroCombat(scores[:, :k].T, covars[["site"]], "site", eb=False)["data"].T
    return scaler.inverse_transform(scores @ pca.components_) + fit, k


@pytest.mark.parametrize("percent_var", [0.95, 0.6])
def test_fit_matches_the_published_algorithm_built_from_neurocombat_and_sklearn(percent_var):
    df, feats = frame()
    ref, k = reference(df, feats, percent_var)
    out, model = cb.covbat(df.assign(saa=df.saa.map({0: "neg", 1: "pos"})), feats, "site", ["age", "sex"], nonlinear=(),
                           label="saa", percent_var=percent_var)
    assert model["n_pc"] == k and 1 < k < len(feats)
    np.testing.assert_allclose(out[feats].to_numpy(), ref, rtol=0, atol=1e-8)


def _eb_prior_variance_divisor_n(z, g_hat, d_hat, conv=1e-4):
    """`harmonize._eb` with one change: the prior variance of the site shifts takes the divisor n (numpy's default),
    as in the ComBat that the authors' Python script carries; PIE, neuroCombat and sva divide by n - 1."""
    n = len(z)
    g_bar, t2 = g_hat.mean(), g_hat.var(ddof=0)
    m, s2 = d_hat.mean(), d_hat.var(ddof=1)
    a, b = (2 * s2 + m ** 2) / s2, (m * s2 + m ** 3) / s2
    g_old, d_old = g_hat, d_hat
    while True:
        g = (t2 * n * g_hat + d_old * g_bar) / (t2 * n + d_old)
        d = (0.5 * ((z - g) ** 2).sum(0) + b) / (n / 2 + a - 1)
        change = max((abs(g - g_old) / g_old).max(), (abs(d - d_old) / d_old).max())
        g_old, d_old = g, d
        if change <= conv:
            return g, d


@pytest.mark.skipif(not os.environ.get("PIE_COVBAT_REFERENCE"), reason="needs a local copy of the authors' covbat.py")
def test_equals_the_authors_own_script_but_for_two_known_details(monkeypatch):
    """Against the authors' Python script itself (github.com/andy1764/CovBat_Harmonization, Python/covbat.py; no
    license is stated, so it is not kept in this repository: PIE_COVBAT_REFERENCE names a local copy). The file is
    run as it is; the one pandas call it uses that pandas 2 removed is supplied from here.

    PIE's whole function equals the script's to rounding error once two details are set as the script has them:
    the divisor of one prior variance in the first ComBat, and how the components are counted."""
    spec = importlib.util.spec_from_file_location("authors_covbat", os.environ["PIE_COVBAT_REFERENCE"])
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    monkeypatch.setattr(pd.Series, "iteritems", pd.Series.items, raising=False)
    df, feats = frame()
    cov = ["age", "male", "saa"]
    df = df.assign(male=(df.sex == "M").astype(float), saa=df.saa.astype(float))
    df = df.assign(**{c: (df[c] - df[c].mean()) / df[c].std() for c in cov})
    ids = [f"s{i}" for i in range(len(df))]
    data = pd.DataFrame(df[feats].to_numpy().T, index=feats, columns=ids)

    def theirs(**kw):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return ref.covbat(data.copy(), pd.Series(df.site.to_numpy(), index=ids), df[cov].set_axis(ids), cov, **kw).to_numpy().T

    ours = lambda **kw: cb.covbat(df, feats, "site", cov, nonlinear=(), **kw)
    out, model = ours()
    k = model["n_pc"]
    # As PIE ships: the only difference is the first ComBat's prior variance (n - 1 here, n there), about 1e-3.
    assert 1e-6 < np.abs(out[feats].to_numpy() - theirs(n_pc=k)).max() < 1e-2
    monkeypatch.setattr(h, "_eb", _eb_prior_variance_divisor_n)
    out_n, model_n = ours(n_pc=k)
    np.testing.assert_allclose(out_n[feats].to_numpy(), theirs(n_pc=k), rtol=0, atol=1e-9)
    # The script rounds every component's variance share to 4 decimals before it sums them; the authors' R function
    # and PIE do not. With the script's count, PIE gives the script's default result.
    k_script = int(np.min(np.where(np.cumsum(np.round(model_n["explained"], 4)) > 0.95)) + 1)
    assert abs(k_script - model_n["n_pc"]) <= 1
    np.testing.assert_allclose(ours(n_pc=k_script)[0][feats].to_numpy(), theirs(), rtol=0, atol=1e-9)


def test_no_components_is_combat_and_all_components_change_every_direction():
    df, feats = frame()
    com, _ = h.combat(df, feats, "site", COV)
    none, m0 = cb.covbat(df, feats, "site", COV, n_pc=0)
    full, m1 = cb.covbat(df, feats, "site", COV, percent_var=1.0)
    np.testing.assert_allclose(none[feats].to_numpy(), com[feats].to_numpy(), rtol=0, atol=1e-10)
    assert m0["n_pc"] == 0 and m1["n_pc"] == len(feats) and abs(m1["explained"].sum() - 1) < 1e-12
    assert np.abs(full[feats].to_numpy() - com[feats].to_numpy()).max() > 0.1


def site_scores(out, model, df):
    """Per site: mean and variance of the fitted leading components' scores of the harmonised residuals."""
    x = (out[model["features"]].to_numpy() - cb._fitted(model["combat"], df) - model["center"]) / model["scale"]
    s = pd.DataFrame(x @ model["components"].T).groupby(df["site"].to_numpy())
    return s.mean().to_numpy(), s.var().to_numpy()


def test_leading_component_scores_get_one_mean_and_variance_in_every_site():
    df, feats = frame()
    com, _ = h.combat(df, feats, "site", COV)
    out, model = cb.covbat(df, feats, "site", COV)
    mean_c, var_c = site_scores(com, model, df)
    mean_v, var_v = site_scores(out, model, df)
    assert (var_c.max(0) / var_c.min(0))[:2].min() > 2           # ComBat leaves the sites' covariance different
    assert (var_v.max(0) / var_v.min(0)).max() < 1 + 1e-9 and np.abs(mean_v).max() < 1e-9
    # the feature-wise harmonisation is kept: the sites' feature means still agree
    resid = lambda t: (t[feats] - cb._fitted(model["combat"], df)).join(df["site"])
    spread = lambda t: np.ptp(resid(t).groupby("site")[feats].mean().to_numpy(), axis=0).max()
    assert spread(out) < 0.05 and spread(df) > 1


def test_prediction_mode_fits_in_fold_and_applies_to_held_out_rows():
    df, feats = frame()
    train = df.sample(frac=0.7, random_state=0)
    test = df.drop(train.index)
    fitted, model = cb.covbat(train, feats, "site", COV)
    pd.testing.assert_frame_equal(cb.covbat_apply(model, train), fitted)
    out = cb.covbat_apply(model, test)
    com = h.combat_apply(model["combat"], test)
    _, var_c = site_scores(com, model, test)
    _, var_v = site_scores(out, model, test)
    ratio_c, ratio_v = (var_c.max(0) / var_c.min(0))[:2].max(), (var_v.max(0) / var_v.min(0))[:2].max()
    assert ratio_c > 2 and ratio_v < 0.7 * ratio_c               # held-out rows: sampling noise keeps it above 1
    with pytest.raises(ValueError, match="'D'"):
        cb.covbat_apply(model, test.assign(site="D"))
    _, inference = cb.covbat(train.assign(dx=train.saa), feats, "site", ["age", "sex"], label="dx")
    with pytest.raises(ValueError, match="inference mode"):
        cb.covbat_apply(inference, test.assign(dx=test.saa))


def test_fewer_rows_than_features_keeps_what_the_components_do_not_span():
    df, feats = frame(n=(8, 6, 6), p=24)
    train, test = df.iloc[::2], df.iloc[1::2]
    fitted, model = cb.covbat(train, feats, "site", ["age"], nonlinear=(), percent_var=1.0)
    assert model["components"].shape[0] <= len(train) < len(feats)
    out, com = cb.covbat_apply(model, test), h.combat_apply(model["combat"], test)
    change = (out[feats].to_numpy() - com[feats].to_numpy()) / model["scale"]
    null = np.linalg.svd(model["components"])[2][model["components"].shape[0]:]      # directions outside the components
    assert np.abs(change @ null.T).max() < 1e-9 and np.abs(change).max() > 1e-3
    pd.testing.assert_frame_equal(cb.covbat_apply(model, train), fitted)


def test_score_shrinkage_pulls_each_site_towards_the_average_and_ignores_component_signs():
    df, feats = frame()
    _, plain = cb.covbat(df, feats, "site", COV)
    _, shrunk = cb.covbat(df, feats, "site", COV, score_eb=True)
    assert plain["n_pc"] == shrunk["n_pc"] and not np.allclose(plain["score_delta"], shrunk["score_delta"])
    assert np.ptp(shrunk["score_delta"], axis=1).max() < np.ptp(plain["score_delta"], axis=1).max()
    assert np.abs(shrunk["score_gamma"]).max() <= np.abs(plain["score_gamma"]).max()
    rng = np.random.default_rng(0)
    z = rng.normal(0.2, 1.3, (12, 8)) * np.linspace(0.6, 1.6, 8)
    sign = np.array([1, -1, 1, 1, -1, -1, 1, -1.0])                 # a component's sign is arbitrary
    g, d = cb._eb_scores(z, z.mean(0), z.var(0, ddof=1))
    gf, df_ = cb._eb_scores(z * sign, (z * sign).mean(0), z.var(0, ddof=1))
    np.testing.assert_allclose(gf, g * sign, rtol=0, atol=1e-12)
    np.testing.assert_allclose(df_, d, rtol=0, atol=1e-12)
