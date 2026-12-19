"""Prospective CC0 pilot statistics. No output of participant identifiers."""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from external_process import DIGEST
from imaging_scanner_followup import offsets, study
from pie.imaging import fastsurfer, manifest
from pie.imaging.features import _clean

K = study.KEYS
STRUCT = study.STRUCT


def auc(x, labels):
    diff = x[labels, None] - x[~labels][None, :]
    return float(np.mean((diff > 0) + .5 * (diff == 0)))


def age_arm(d, key):
    scores, null, site = [], [], {}
    for (s, _), g in d.groupby(["site", "sex"]):
        x = g[key].to_numpy(float)
        a = auc(x, g.age.eq("O").to_numpy())
        scores.append(a)
        site.setdefault(s, []).append(a)
        null.append([auc(x, np.isin(np.arange(4), idx)) for idx in itertools.combinations(range(4), 2)])
    permutations = np.array(list(itertools.product(*null))).mean(1)
    observed = np.mean(scores)
    tail = int((permutations >= observed).sum())
    return {"auc": float(observed), "tail": tail, "assignments": len(permutations),
            "p_exact_one_sided": tail / len(permutations),
            "auc_by_site": {s: float(np.mean(z)) for s, z in site.items()},
            "median_ml": d.groupby("age")[key].median().to_dict(),
            "zero_masks": int((d[key] == 0).sum()),
            "zero_by_age": d[key].eq(0).groupby(d.age).sum().to_dict()}


def aging(d):
    if (len(d) != 16 or d.person.nunique() != 16 or set(d.site) != {"1", "2"} or set(d.sex) != {"F", "M"}
            or set(d.age) != {"Y", "O"} or not (d.groupby(["site", "sex", "age"]).size() == 2).all()
            or not np.isfinite(d[["seed", "candidate"]]).all().all()
            or (d.seed < 0).any() or (d.candidate < d.seed).any()):
        raise ValueError("Incomplete or invalid FLAIR panel")
    a, c = [age_arm(d, k) for k in ("seed", "candidate")]
    return {"usable": len(d), "seed": a, "candidate": c, "paired_auc_change": c["auc"] - a["auc"],
            "pilot_pass": c["auc"] > .5 and c["p_exact_one_sided"] <= .05}


def spread(d):
    v, df, _, names = study._spread(d, K, minimum=3)
    if len(names) != d["sub"].nunique() or not np.isfinite(v).all():
        raise ValueError("Incomplete panel")
    pooled = study._by_structure(study._pooled(v, df), K, STRUCT)
    each = study._by_structure(np.sqrt(v) * 100, K, STRUCT)
    return (np.array(list(pooled.values())), np.column_stack(list(each.values())),
            d.groupby("sub")[K].mean().std(ddof=1).to_numpy())


def compare(raw, adjusted):
    if not raw.index.equals(adjusted.index) or not np.isfinite(adjusted[K]).all().all() or not (adjusted[K] > 0).all().all():
        raise ValueError("Unpaired or invalid adjusted scans")
    a, per, between = spread(raw)
    b, per_b, between_b = spread(adjusted)
    if np.any(a <= 0) or np.any(per <= 0) or np.any(between <= 0):
        raise ValueError("Indeterminate ratio")
    r, retention = b / a, between_b / between
    return {"raw_cv_pct": dict(zip(STRUCT, a.tolist())), "corrected_cv_pct": dict(zip(STRUCT, b.tolist())),
            "ratios": dict(zip(STRUCT, r.tolist())), "median": float(np.median(r)), "lower": int((r < 1).sum()),
            "anonymous_person_medians": np.sort(np.median(per_b / per, axis=1)).tolist(),
            "retention": dict(zip(K, retention.tolist())),
            "retained": int(((retention >= .90) & (retention <= 1.10)).sum())}


def scanner(d):
    if (len(d) != 18 or d["sub"].nunique() != 3 or set(d.year) != {1, 2}
            or set(d.scanner) != {"CMH", "MRC", "ZHH"} or d.duplicated(["sub", "year", "scanner"]).any()
            or d[["sub", "year", "scanner"]].isna().any().any() or not d.index.is_unique
            or not np.isfinite(d[K]).all().all() or not (d[K] > 0).all().all()):
        raise ValueError("Incomplete or invalid SPINS panel")
    out = {"sessions": len(d), "people": 3}
    d = d.copy().assign(phase="pre")
    first = d[d.year == 1]
    for y in [1, 2]:
        test = d[d.year == y]
        fits = [offsets(first[first["sub"] != p], g, K) for p, g in test.groupby("sub")]
        corrected = pd.concat(fits, verify_integrity=True).loc[test.index]
        out[f"year_{y}"] = compare(test, corrected)
    result = out["year_2"]
    out["pilot_pass"] = result["median"] < 1 and result["lower"] >= 4 and result["retained"] == len(K)
    return out


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_t1(path):
    d = fastsurfer.parse_stats(path)
    measures = {k if k.endswith("Vol") else "vol_" + _clean(k): v for k, v in d.items()}
    use = {k: measures[k] for k in ["BrainSegVol", *manifest.T1_NONEMPTY_VOLUMES]}
    if not np.isfinite(list(use.values())).all() or not manifest.QC["t1"](pd.DataFrame([use])).iat[0]:
        raise ValueError("PIE T1 QC failure")
    return use


def get_masks(folder, tag):
    path = folder / "scans" / (tag + "_FLAIR.nii.gz")
    masks = folder / "masks" / tag
    raw = nib.load(path)
    s = json.loads((masks / "summary.json").read_text())
    if s["input_sha256"] != digest(path) or s["seed_source"] != "truenet_mwsc_fastsurfer_0.5":
        raise ValueError("Prediction provenance")
    values, prev = {}, None
    for name in ["seed", "candidate"]:
        m = nib.load(masks / (name + ".nii.gz"))
        a = np.asarray(m.dataobj)
        if (m.shape != raw.shape or not np.allclose(m.affine, raw.affine, rtol=0, atol=1e-3)
                or not np.isin(a, [0, 1]).all() or (prev is not None and np.any(prev > a))):
            raise ValueError("Mask geometry or nesting")
        values[name] = float(a.sum() * float(np.prod(raw.header.get_zooms())) / 1000)
        if not np.isclose(values[name], s[name + "_ml"]):
            raise ValueError("Volume checksum")
        prev = a
    return values


def run(folder):
    source = folder / "selection.json"
    if digest(source) != DIGEST:
        raise ValueError("Unregistered input manifest")
    result = {"selection_sha256": DIGEST}
    panel = json.loads(source.read_text())
    for code, group, expected, fn in [("F", "flair", 16, aging), ("S", "scanner", 18, scanner)]:
        good, errors = [], {}
        for x in [p for p in panel if p["tag"].startswith(code)]:
            tag = x["tag"]
            try:
                for k, (n, md5) in x["objects"].items():
                    scan = folder / "scans" / (tag + ("_T1w.nii.gz" if k.endswith("_T1w.nii.gz") else "_FLAIR.nii.gz"))
                    if scan.stat().st_size != n or hashlib.md5(scan.read_bytes()).hexdigest() != md5:
                        raise ValueError("Input changed")
                volumes = get_t1(folder / "fs" / tag / fastsurfer.STATS_FILE)
                if code == "F":
                    good.append({**x, **get_masks(folder, tag)})
                else:
                    good.append(dict(sub=x["person"], year=x["year"], scanner=x["site"], **volumes))
            except (OSError, ValueError, KeyError, nib.filebasedimages.ImageFileError) as e:
                name = str(e) if isinstance(e, ValueError) else type(e).__name__
                errors[name] = errors.get(name, 0) + 1
        output = {"expected": expected, "usable_sessions": len(good), "errors": errors, "pilot_pass": None}
        if len(good) == expected:
            try:
                output.update(fn(pd.DataFrame(good)))
            except ValueError as e:
                output["inconclusive"] = str(e)
        result[group] = output
    return result


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
