"""A synthetic balanced panel checks the locked evaluation and fold boundaries."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import volume_combat_followup as runner


def synthetic():
    n, levels = runner.EXPECTED["thp"]
    rng = np.random.default_rng(204)
    d = pd.DataFrame(np.exp(rng.normal(6, .2, (n * len(levels), 91))), columns=runner.FEATURES)
    return d.assign(sub=np.repeat(np.arange(n), len(levels)), scanner=np.tile(levels, n),
                    age=np.nan, sex=np.nan, eTIV=rng.normal(1.5e6, 1e5, len(d)), qc_pass=1)


def test_gate(tmp_path):
    path = tmp_path / "features.csv"
    d = synthetic()
    for a in (d, d.iloc[1:], d.assign(sub=None), d.assign(qc_pass=0), d.assign(eTIV=np.nan),
              d.assign(**{runner.FEATURES[0]: 0})):
        a.to_csv(path, index=False)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if a is d:
            assert runner.read_table(path, digest, "thp")[1] == ["eTIV"]
        else:
            with pytest.raises(ValueError):
                runner.read_table(path, digest, "thp")
    with pytest.raises(ValueError, match="digest"):
        runner.read_table(path, "wrong", "thp")


def test_group_refit_and_fast_path():
    d = synthetic()
    g = [part for _, part in d.groupby("sub")]
    x = d[runner.FEATURES].to_numpy().reshape(5, 8, -1)
    c = runner.cubes(g, np.ones(5, int), ["eTIV"], runner.MODES)
    assert set(runner.statistics(c)) == {"raw", *runner.MODES}
    np.testing.assert_allclose(c["paired_location"], runner._paired_predictions(x)[:, :, runner.AT])
    w = np.array([2, 0, 1, 1, 1])
    c = runner.cubes(g, w, ["eTIV"], ["paired_location"])
    # Both copies of the first traveller must use only the last three for training.
    expected = x[0] * np.exp(-runner.paired_log_shifts(x[2:]))
    for copy in c["paired_location"][:2]:
        np.testing.assert_allclose(copy, expected[:, runner.AT])
    assert not runner.cubes(g, [3, 2, 0, 0, 0], ["eTIV"], runner.MODES)
