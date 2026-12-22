"""Matched synthetic readout and geometry sensitivity after the main experiments."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging import regional_phantom as ph
from pie.imaging.regional_evidence import _interval, _paired_loss
from pie.imaging.regional_signal import (
    UnresolvedRegion, backus_gilbert, fixed_region_weights, fractional_weights, tissue_weights,
)
from simulate_regional_signal import measurements

PLAN = "ccabec82e7d4eb88fe382d5b4793f8a50a09f5529ed1e6c6ead89e0da4d37fbb"
READOUTS = ("magnitude", "real", "noise_free")
MAPPING = ("routine", "accurate")


def validate_same(record, previous):
    if record["reason"] != previous["reason"]:
        raise ValueError("Changed original fit status")
    for key in ("signal", "f90", "f0"):
        if key in previous:
            np.testing.assert_allclose(record[key], previous[key], atol=1.e-8, rtol=0.)


def trial(scene, case, pos, original):
    centers, grid = ph.geometry(scene.phase, pos)
    h = ph.estimated_operator(centers, grid)
    sd = ph.SD[1]
    truth = ph.curves(scene, 1, 90.)[:1, :2].mean(1)
    pairs = {"fixed_te": [90., 90.], "variable_te": [65., 115.]}
    observations = {mode: {} for mode in READOUTS}
    for idx in (0, 1):
        keys = (case, 3, 1, pos, 0, idx)
        mix = ph.render(scene, centers, grid, 1, ph.stream(*keys, 0))
        for te in (90., pairs["variable_te"][idx]):
            for mode in READOUTS:
                observations[mode][idx, te] = ph.observe(
                    ph.curves(scene, 1, te)[:1], mix, sd, ph.stream(*keys, 1), readout=mode)
    result = {}
    for mapping in MAPPING:
        estimated = ph.estimated_geometry(scene, case, int(mapping == "routine"))
        x = h @ ph.templates(estimated)
        occ = ph.occupancy(centers, grid, estimated)
        methods = dict(fixed=lambda: fixed_region_weights(centers, occ, grid),
                       fractional=lambda: fractional_weights(x[:, 0]),
                       separate=lambda: tissue_weights(x),
                       bg=lambda: backus_gilbert(h, ph.templates(estimated, shifted=True)))
        values = {}
        for method, fn in methods.items():
            try:
                w = fn()
            except UnresolvedRegion as issue:
                w, reason = None, str(issue)
            names = [method]+(list(pairs) if method == "separate" else [])
            for key in names:
                values[key] = {}
                echoes = pairs.get(key, [90.])
                for mode in READOUTS:
                    if w is None:
                        record = dict(reason=reason)
                    else:
                        data = np.stack([w @ observations[mode][i, te]
                                         for i, te in enumerate(echoes)], axis=1)
                        record = measurements(data, echoes, sd*np.linalg.norm(w) if mode != "noise_free" else 0.,
                                              truth, predicted=key in pairs)[0]
                    values[key][mode] = record
                    if mapping == "routine" and mode == "magnitude":
                        validate_same(record, original[key]["states"][0])
        result[mapping] = values
    return dict(case=case, position=pos, truth90=scene.fraction,
                truth0=ph.fraction_at_zero(scene), cells=result)


def summarize(rows):
    if [(r["case"], r["position"]) for r in rows] != [(i, j) for i in range(48) for j in (0, 1)]:
        raise ValueError("Incomplete matched sensitivity study")
    output = {}
    for key in sorted(rows[0]["cells"]["routine"]):
        echo = "0" if key.endswith("_te") else "90"
        scores, cells = {}, {}
        for mapping in MAPPING:
            for mode in READOUTS:
                name = mapping+"_"+mode
                values = [r["cells"][mapping][key][mode] for r in rows]
                errors = np.array([100*abs(x.get("f"+echo, np.nan)-row["truth"+echo])
                                   for x, row in zip(values, rows, strict=True)])
                scores[name] = _paired_loss(errors.reshape(48, 2))
                cells[name] = dict(loss=float(np.median(scores[name])),
                                   failed=int((~np.isfinite(errors)).sum()),
                                   boundary=sum(x.get("boundary", False) for x in values))
        comparisons = {}
        for label, old, new in (("geometry", "routine_magnitude", "accurate_magnitude"),
                                ("magnitude", "routine_magnitude", "routine_real"),
                                ("noise", "routine_real", "routine_noise_free")):
            stats = _interval(scores[old]-scores[new])
            comparisons[label] = dict(reduction=stats["reduction"], ci95=stats["ci95"])
        output[key] = dict(cells=cells, comparisons=comparisons)
    return output


def boundaries(panel):
    states = [s for row in panel for s in row["methods"]["variable_te"]["states"]]
    hits = {"water_short": 0, "water_long": 0, "tissue_short": 0, "tissue_long": 0, "other": 0}
    for s in states:
        if not s.get("boundary"):
            continue
        active = []
        for name, limits in (("water", (180., 3000.)), ("tissue", (30., 160.))):
            for end, limit in zip(("short", "long"), limits):
                if abs(90./s[name+"_ms"]-90./limit) < 1.e-5:
                    active.append(name+"_"+end)
        for name in active or ["other"]:
            hits[name] += 1
    return hits


def run(out):
    plan = out/"release/registration/diagnostic.md"
    if sha256(plan.read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed diagnostic plan")
    for line in plan.read_text().splitlines()[-6:]:
        digest, name = line.split()
        if sha256((out/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed prior evidence")
    panels = [[r for r in json.loads((out/(k+"_records.json")).read_bytes()) if r["condition"] == "routine"]
              for k in ("spatial", "echo")]
    rows = []
    for a, b in zip(*panels, strict=True):
        i, pos = a["case"], a["position"]
        if (i, pos) != (b["case"], b["position"]):
            raise ValueError("Unpaired cases")
        rows.append(trial(ph.anatomy(i), i, pos, a["methods"] | b["methods"]))
    seal(out/"diagnostic_records.json", rows)
    seal(out/"diagnostic.json", dict(methods=summarize(rows), boundaries=boundaries(panels[1])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
