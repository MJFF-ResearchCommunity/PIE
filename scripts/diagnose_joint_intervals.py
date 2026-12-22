"""Isolate the effect of grouped calibration on the two spatial weight designs."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging import regional_phantom as ph
from pie.imaging.joint_evidence import PANELS, _metrics
from pie.imaging.joint_experiment import _generate, _measure, _prior
from pie.imaging.region_uncertainty import interval_multiplier
from pie.imaging.regional_joint import joint_signal

PLAN = "5c672247cc50bebcfc49ee96487957decb611c0a8805bee3e0aacdfaa9955700"


def read(folder, name):
    return json.loads((folder/(name+".json")).read_bytes())


def calibrate_joint(folder, panel):
    robust = read(folder, "calibration_records")
    records = []
    for case in PANELS[panel][0]:
        scene = replace(ph.anatomy(case), center=ph.stream(case, 10).uniform(-1., 1., 3))
        geometry = ph.estimated_geometry(scene, case, 1)
        for pos in (0, 1):
            check = robust[len(records)]
            if (check["case"], check["position"], check["truth"]) != (case, pos, scene.fraction):
                raise ValueError("Mismatched anatomy")
            np.testing.assert_array_equal(geometry.center-scene.center, check["initial_offset"])
            view = _generate(scene, case, 1, pos)
            prior = _prior(geometry, view.centers, view.grid)
            record = _measure(joint_signal(prior, view.readings[0], noise_sd=ph.SD[1]))
            records.append(dict(case=case, position=pos, truth=scene.fraction, **record))
    def values(k):
        return np.array([s.get(k, np.nan) for s in records]).reshape(64, 2)
    factor = interval_multiplier([s["truth"] for s in records[::2]], values("f"), values("sd"))
    return dict(multiplier=factor, panel=panel, observations=records)


def paired_average(a, b):
    delta = a-b
    draws = np.random.default_rng(2026122211).choice(delta, (10000, 64)).mean(1)
    return dict(reduction=float(delta.mean()), ci95=np.percentile(draws, [2.5, 97.5]).tolist())


def report(folder):
    factors = {"joint": read(folder, "interval_calibration")["multiplier"],
               "robust": read(folder, "calibration")["multiplier"]}
    out = {}
    for level in ("routine", "stress"):
        cells, results = {}, {}
        for method in ("joint", "robust"):
            rows = [r for r in read(folder, method+"_records") if r["condition"] == level]
            for suffix, factor in (("_raw", 1.96), ("_cal", factors[method])):
                stats, loss = _metrics(rows, method, factor)
                if method == "joint" and suffix == "_raw":
                    if stats != read(folder, "joint")[level]["metrics"]["joint"]:
                        raise ValueError("Changed joint interval baseline")
                key = method+suffix
                results[key] = loss
                cells[key] = dict(positions=stats["covered"], groups=stats["both"],
                                  median_width=stats["width"]["loss"],
                                  median_score=stats["score"]["loss"],
                                  mean_score=float(loss["score"].mean()))
        changes = {}
        for a, b in (("joint_raw", "joint_cal"), ("joint_cal", "robust_cal")):
            changes[a+"_minus_"+b] = {k: paired_average(results[a][k], results[b][k])
                                       for k in ("score", "width")}
        out[level] = dict(cells=cells, changes=changes)
    return out


def run(out, *, locks=False):
    if sha256((out/"release/registration/intervals.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Wrong diagnostic plan")
    for panel in PANELS:
        folder = out/panel
        if locks:
            seal(folder/"interval_calibration.json", calibrate_joint(folder, panel))
        else:
            for other in PANELS:
                if read(out/other, "interval_calibration")["panel"] != other:
                    raise ValueError("Incorrect calibration")
            seal(folder/"intervals.json", report(folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--locks", action="store_true")
    run(**vars(parser.parse_args()))
