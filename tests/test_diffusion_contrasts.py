from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest

from pie.imaging.diffusion_panel import shell_tensor
from scripts.score_diffusion_panel import compare_shells, contrast, preprocessing, summarize
from scripts.score_diffusion_repeats import score


def test_shells_are_separate_and_never_borrow_directions():
    g = np.random.default_rng(19).normal(size=(3, 70))
    g /= np.linalg.norm(g, axis=0)
    v = np.column_stack([np.zeros(3), g])
    b = np.repeat([0, 700, 1200], [1, 25, 45])
    sides = np.repeat([1, 2], 5)
    y = np.tile(1000 * np.exp(-b * .0009), (10, 1))
    y[0, -1] = 0.
    first = shell_tensor(y, b, v, sides)
    second = shell_tensor(y, b, v, sides, selection="nearest")
    assert (first["shell"], first["directions"], first["valid"]) == (700, 25, 10)
    assert (second["shell"], second["directions"], second["valid"]) == (1200, 45, 9)
    assert second["md"] == pytest.approx(.0009)
    with pytest.raises(ValueError):
        shell_tensor(y, b, v, sides, selection="unknown")


def test_symmetric_percent_and_mandatory_coverage():
    a = [9., 9., 9.]
    b = [11., 11., 11.]
    assert contrast(a, b, percent=True)["original"]["bias"] == pytest.approx(20.)
    assert contrast(b, a, percent=True)["original"]["bias"] == pytest.approx(-20.)
    assert not contrast(a, [9., 9., None], percent=True, target=(5., 10.))["passed"]
    with pytest.raises(ValueError):
        contrast(a, [9., 9., 0], percent=True)


def test_scanner_mean_requires_both_repeats():
    d = dict(valid=6, total=6, median_rmse=.05, shell=700, fa=.3, md=.001)
    rows = [[{"dti": dict(d)} for _ in range(4)] for _ in range(3)]
    rows[1][2]["dti"]["fa"] = None
    rows[2][3]["dti"]["fa"] = .7
    result = summarize(rows, ["dti"], scanner=True)["dti"]
    assert result["fa"]["pairs"] == 2 and result["md_pct"]["pairs"] == 3
    assert result["fa"]["original"]["bias"] == pytest.approx(.1)
    assert "passed" not in result


def test_preprocessing_uses_people_not_scans():
    raw = [[{"original": dict(valid=[4, 4], total=[5, 5], drift_r=.9, dice=.91)}
            for _ in range(2)] for _ in range(11)]
    revised = deepcopy(raw)
    for pair in revised:
        pair[0]["original"]["valid"] = [5, 5]
    change = preprocessing(raw, revised)
    assert change["yield"]["people"] == 11
    assert change["yield"]["ci95"] == pytest.approx([.1, .1])


def test_comparison_aborts_on_unmatched_dti():
    roster = {str(k): {s: {"dti": {"fa": .1}} for s in ("Prisma1", "Prisma2", "Skyra1", "Skyra2")}
              for k in range(38)}
    changed = deepcopy(roster)
    changed["5"]["Skyra2"]["dti"]["fa"] = .11
    with pytest.raises(ValueError, match="replay"):
        compare_shells(changed, roster)


def test_constrained_pass_requires_interior_and_matching_lock(tmp_path):
    record = dict(total=[10, 10], valid=[10, 10], mean=.20, median=.20, high=0, dice=.91,
                  baseline_nrms=0., drift_r=.9, boundary=10, issue="",
                  interior={"mean": None, "median": None})
    points = {str(k): {f"ses-0{v}": record for v in range(1, 5)} for k in range(11)}
    path = tmp_path / "values.json"
    path.write_text(json.dumps(points))
    digest = sha256(path.read_bytes()).hexdigest()
    result = score(path, digest, "valladolid", constrained=True)["higher"]
    assert result["agreement"]["target_met"] and not result["both_passed"]
    assert result["interior"]["pairs"] == 0 and result["boundary"] == 220
    path.write_text("{}")
    with pytest.raises(ValueError, match="lock"):
        score(path, digest, "valladolid", constrained=True)
