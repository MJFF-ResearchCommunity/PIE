"""Test scanner repeat mechanisms without choosing participants by outcome."""
import argparse
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.nigral_agreement import _median
from pie.imaging.water_diagnostics import influence, rank_sensitivity
from pie.imaging.water_pairs import SEED, compare_measurements, difference
from pie.imaging.water_repeat_probes import paired_probes
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from score_water_sources import compare
from validate_water_sources import PAIRS, _table


def med(x):
    return _median(x, SEED)


def structural(rows, name):
    """Compute within-person differences, never treat the two runs as independent."""
    summary = {}
    for key in ("dice", "precision", "recall"):
        control, candidate = (np.array([r["brain"][arm][key] for r in rows], float).reshape(-1, 2).mean(1)
                              for arm in ("original", name))
        summary[key] = dict(original=med(control), candidate=med(candidate), change=med(candidate-control))
    complete = all(v["change"]["complete"]*2 == len(rows) for v in summary.values())
    summary["guard"] = bool(complete and len(rows) >= 4 and summary["dice"]["change"]["median"] >= 0
                            and summary["precision"]["change"]["ci"][0] >= -.01
                            and summary["recall"]["change"]["median"] >= 0)
    summary["visits"] = len(rows)
    return summary


def check_agreement(current, original):
    for key in ("planned", "complete", "median", "ci", "passed"):
        if current[key] != original[key]:
            raise ValueError("Historic endpoint changed: " + key)


def worse(rows, key):
    return np.array([r.get(key) for r in rows], float).reshape(-1, 2).max(1)


def associations(features, errors):
    return {key: dict(rank_sensitivity(values, errors), levels=med(values))
            for key, values in features.items()}


def broader(prior):
    fits = checked(prior / "fits_antwerp.json", "2bee63ba7584164d19eff38f4cc7e9f90d7866a141d1f7ba96bbc528cbbc8cf5")
    matches = checked(prior / "matches_antwerp.json", "828dbe04d9cb69f6aa4b9d73219e83558342c445671581e421fa06b423e5ac19")
    original = checked(prior / "results_antwerp.json", "81b50e291d7f94c57180ae38a7e799a22d235964c13459411bb7c6ab5454cea4")
    output = {}
    for key in ("prisma", "skyra"):
        indices = np.arange(152).reshape(38, 4)[:, PAIRS[key]]
        values = _table(fits, "atlas", "full", "weaker")[indices]
        score = influence(values)
        main = original["contrasts"][key]["regions"]["atlas"]
        check_agreement(score, main["masks"]["full"]["weaker"])
        metrics = [fits[i]["qc"] for i in indices.ravel()]
        features = {k: worse(metrics, k) for k in
                    ("cv", "relative_noise", "movement", "residual", "uncertain", "opposite")}
        for name in ("coverage", "distance"):
            features[name] = [(item["regions"].get("atlas") or {}).get(name) for item in matches[key]]
        output[key] = dict(original=score, features=associations(features, difference(values)))
    return output


def read(out, row):
    path = out / "scans" / f"{row['index']}.npz"
    if (signature(path) != row["digest"]
            or json.loads(path.with_suffix(".json").read_bytes()) != row):
        raise ValueError("Changed visit checkpoint")
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def probe(out, rows):
    if len(rows) != 20:
        raise ValueError("All scheduled acquisitions are required")
    records = []
    for j in range(0, len(rows), 2):
        first, second = rows[j:j+2]
        if (first["scanner"] != second["scanner"] or first["index"] % 2 != 0
                or first["index"]+1 != second["index"]):
            raise ValueError("Unpaired scanner visits")
        result = paired_probes(read(out, first), read(out, second))
        for i, r in enumerate((first, second)):
            compare(result["estimate"][i], r["control"])
        difference_pp = 100*(second["control"]["mean"]-first["control"]["mean"])
        sides = np.subtract(result["sides"][1], result["sides"][0])*100
        records.append(dict(result, scanner=first["scanner"], signed_pp=difference_pp,
                            absolute_pp=abs(difference_pp), side_pp=sides.tolist()))
    return records

def report(rows, pairs, previous):
    control = np.array([r["control"]["mean"] for r in rows], float).reshape(-1, 2)
    raw = np.array([r["raw"] for r in rows], float).reshape(-1, 2)
    analysis = dict(original=influence(control), raw=influence(raw))
    check_agreement(analysis["original"], previous["composed"])
    check_agreement(analysis["raw"], previous["raw"])
    errors = difference(control)
    sides = np.asarray([p["side_pp"] for p in pairs])
    analysis["sides"] = {k: med(np.abs(d)) for k, d in zip(("left", "right"), sides.T, strict=True)}
    analysis["failed_registration"] = sum(bool(p["issue"]) for p in pairs)
    for name in ("location", "noise", "both"):
        results = [p["noise"] if name == "noise" else p["matched"][name] for p in pairs]
        stats = compare_measurements(results, control)
        ci = stats["change_pp"]["ci"]
        stats.update(improved=bool(stats["passed"] and ci and ci[1] < 0))
        analysis[name] = stats
    features = {}
    for source, keys in (("motion", ("displacement_mm", "rotation_deg")),
                         ("qc", ("gain_change", "uncertain", "residual", "relative_noise")),
                         ("signal", ("cv",))):
        for key in keys:
            features[key] = worse([r[source] for r in rows], key)
    for name in ("global_cv", "shift_mm"):
        features[name] = worse(rows, name)
    for name in ("coverage", "center_mm", "distance_mm"):
        features[name] = [p[name] for p in pairs]
    for name in ("low", "high", "b0"):
        values = np.asarray([r["signal"][name] for r in rows], float).reshape(-1, 2)
        features["change_"+name] = np.abs(values[:, 0]-values[:, 1])
    features["asymmetry_pp"] = np.abs(sides[:, 0]-sides[:, 1])
    analysis.update(features=associations(features, errors), structure=structural(rows, "vote"))
    return analysis


def run(out, prior, alignment):
    rows = json.loads((out / "scanner_inputs.json").read_bytes())
    previous = checked(alignment / "motion.json", "205c3f2c3280b2b7c0b82490e7813213e6629b28313d51ef37bd5ddf8c78258e")
    existing = checked(alignment / "motion_records.json", "17e45128c702e9161a14273c558abc5ed88eac4c4eba6bb4b07cae1d2d727e79")
    for r, original in zip(rows, existing, strict=True):
        if r["scanner"] != original["scanner"] or r["index"] != original["index"]:
            raise ValueError("Unexpected scan order")
        compare(r["control"], original["composed"]["estimate"])
    full = broader(prior)
    pairs = probe(out, rows)
    seal(out / "probe_records.json", pairs)
    output = dict(structure=structural(rows, "vote"), broader=full)
    for name, n in (("Prisma", 4), ("Skyra", 6)):
        scans = [r for r in rows if r["scanner"] == name]
        participants = [p for p in pairs if p["scanner"] == name]
        if len(scans) != 2*n or len(participants) != n:
            raise ValueError("Unexpected scanner totals")
        output[name] = report(scans, participants, previous[name]["errors"])
    seal(out / "scanners.json", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "prior", "alignment"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
