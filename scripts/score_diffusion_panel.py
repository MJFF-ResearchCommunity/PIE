"""Score sealed diffusion panel measurements with participant as the sampling unit."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .collect_icv_repeats import seal
else:
    from collect_icv_repeats import seal
from pie.imaging.repeat_agreement import paired_errors


def read(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Measurement digest mismatch")
    return json.loads(raw)


def contrast(a, b, *, percent=False, target=None):
    x, y = np.asarray(a, float), np.asarray(b, float)
    if percent:
        if (x <= 0).any() or (y <= 0).any():
            raise ValueError("Expected positive diffusivity")
        x, y = np.zeros_like(x), 200 * (y - x) / (x + y)
    result = paired_errors(x, y)
    if target is not None:
        result["passed"] = bool(result["complete"] and result["original"]["absolute"]["median"] <= target[0]
                                and result["original"]["absolute"]["ci95"][1] <= target[1])
    return result


def vector(pairs, method, field, *, interior=False):
    def value(record):
        item = record.get(method, {})
        if interior:
            item = item.get("interior", {})
        return item.get(field)

    return np.array([[value(record) for record in pair] for pair in pairs], float)


def summarize(pairs, methods, *, fsl=False, scanner=False):
    """For scanner offsets take both repeats or neither for each system."""
    def endpoint(method, metric, target, *, interior=False):
        a = vector(pairs, method, metric, interior=interior)
        if scanner:
            a = a.reshape(len(a), 2, 2).mean(axis=2)
        return contrast(*a.T, percent=metric == "md", target=None if scanner else target)

    records = [r for pair in pairs for r in pair]
    summary = {}
    if "dti" in methods:
        dti = dict(fa=endpoint("dti", "fa", (.03, .05)), md_pct=endpoint("dti", "md", (5., 10.)))
        if not scanner:
            dti["passed"] = dti["fa"]["passed"] and dti["md_pct"]["passed"]
            tensors = [r["dti"] for r in records if "dti" in r]
            rmse = [t["median_rmse"] for t in tensors if t["median_rmse"] is not None]
            dti.update(total=sum(t["total"] for t in tensors), valid=sum(t["valid"] for t in tensors),
                       median_rmse=float(np.median(rmse)) if rmse else None,
                       shells=sorted({t["shell"] for t in tensors}))
        summary["dti"] = dti
    for method in set(methods) - {"dti"}:
        fw = endpoint(method, "mean", (.03, .05))
        if not scanner:
            fits = [r[method] for r in records if method in r]
            fw["total"] = sum(sum(t.get("total", [])) for t in fits)
            fw["valid"] = sum(sum(t.get("valid", [])) for t in fits)
            fw["boundary"] = sum(t.get("boundary", 0) for t in fits)
        if method == "local":
            fw["interior"] = endpoint(method, "mean", (.03, .05), interior=True)
            if not scanner:
                fw["both_passed"] = fw["passed"] and fw["interior"]["passed"]
        summary[method] = fw
    if fsl:
        summary["fsl"] = {}
        for field in ("fa", "md"):
            for col, visit in enumerate(("test", "retest")):
                source = vector(pairs, "fsl", field)[:, col]
                estimate = vector(pairs, "dti", field)[:, col]
                summary["fsl"][visit + "_" + field] = contrast(source, estimate, percent=field == "md")
    if any("zero_median" in r.get("original", {}) for r in records):
        summary["reference"] = {key: np.percentile([r["original"][key] for r in records], [0, 50, 100]).tolist()
                                for key in ("zero_median", "zero_iqr", "supplied_median")}
    return summary


def delta(first, second, *, seed=20261219):
    """Mean paired change after averaging both repeat differences within each person."""
    x = (np.asarray(second, float) - np.asarray(first, float)).mean(axis=1)
    valid = x[np.isfinite(x)]
    result = {"expected": len(x), "people": len(valid)}
    if len(valid):
        idx = np.random.default_rng(seed).integers(0, len(valid), size=(10000, len(valid)))
        result.update(mean=float(valid.mean()), ci95=np.percentile(valid[idx].mean(axis=1), [2.5, 97.5]).tolist())
    return result


def preprocessing(raw, corrected):
    def measure(pairs, key):
        def get(scan):
            record = scan["original"]
            if key == "yield":
                if not sum(record.get("total", [])):
                    return None
                return sum(record["valid"]) / sum(record["total"])
            return record[key]
        return [[get(r) for r in pair] for pair in pairs]

    return {key: delta(measure(raw, key), measure(corrected, key)) for key in ("yield", "drift_r", "dice")}


def compare(original, corrected, *, antwerp=False):
    if antwerp:
        groups = {"Prisma": ("Prisma1", "Prisma2"), "Skyra": ("Skyra1", "Skyra2")}
        n = 38
    else:
        groups = {"higher": ("ses-02", "ses-04"), "lower": ("ses-01", "ses-03")}
        n = 11
    keys = {k for runs in groups.values() for k in runs}
    if len(original) != n or any(set(row) != keys for row in original.values()):
        raise ValueError("Incomplete original panel")
    if not antwerp and (original.keys() != corrected.keys()
                        or any(set(d) != {"test", "retest"} for d in corrected.values())):
        raise ValueError("Corrected participant mismatch")
    people = sorted(original)
    results = {}
    for key, runs in groups.items():
        raw = [[original[p][visit] for visit in runs] for p in people]
        if antwerp:
            results[key] = summarize(raw, ["dti", "original", "local"])
            continue
        matched = [[corrected[p][visit][key] for visit in ("test", "retest")] for p in people]
        methods = ["dti", "original"] + (["wide", "local"] if key == "higher" else [])
        results[key] = dict(raw=summarize(raw, ["dti", "original"]),
                            corrected=summarize(matched, methods, fsl=key == "higher"),
                            corrected_minus_raw=preprocessing(raw, matched))
    if antwerp:
        all_runs = [[original[p][v] for v in ("Prisma1", "Prisma2", "Skyra1", "Skyra2")] for p in people]
        results["Skyra_minus_Prisma"] = summarize(all_runs, ["dti", "original", "local"], scanner=True)
    return results


def compare_shells(current, earlier):
    systems = {"Prisma": ("Prisma1", "Prisma2"), "Skyra": ("Skyra1", "Skyra2")}
    names = sum(systems.values(), ())
    if (len(current) != 38 or current.keys() != earlier.keys()
            or any(set(c) != set(names) for c in current.values())):
        raise ValueError("Incomplete acquisition comparison")
    repeats = [{"dti": current[p][k].get("dti"), "earlier": earlier[p][k].get("dti")}
               for p in current for k in names]
    if not all(d["dti"] == d["earlier"] for d in repeats):
        raise ValueError("Original DTI replay mismatch")
    results = {"exact_replays": len(repeats)}
    for name, scans in {**systems, "Skyra_minus_Prisma": names}.items():
        pairs = [[current[p][k] for k in scans] for p in sorted(current)]
        candidate = [[{"dti": r["nearest"]} if "nearest" in r else {} for r in pair] for pair in pairs]
        results[name] = summarize(candidate, ["dti"], scanner=len(scans) == 4)["dti"]
        if len(scans) == 4:
            continue
        def coverage(key):
            return [[r[key]["valid"] / r[key]["total"] if key in r else None for r in pair] for pair in pairs]

        results[name]["gain"] = delta(coverage("dti"), coverage("nearest"))
        for metric in ("fa", "md"):
            x, y = (vector(pairs, k, metric) for k in ("dti", "nearest"))
            keep = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
            x[~keep] = np.nan
            y[~keep] = np.nan
            if metric == "md":
                x = 100 * x / x.mean(axis=1, keepdims=True)
                y = 100 * y / y.mean(axis=1, keepdims=True)
            results[name]["common_" + metric] = paired_errors(
                x[:, 0], x[:, 1], variant_first=y[:, 0], variant_second=y[:, 1])
    return results


def run(root, study, digest, earlier, corrected=None):
    native = read(root / (study + "-panel.json"), digest)
    if study == "nearest":
        report = compare_shells(native, read(root / "antwerp-panel.json", earlier))
        report.update(native_lock=digest, comparison_lock=earlier)
        seal(root / "nearest-mechanisms.json", report)
        return
    prior = read(root / (study + "-measurements.json"), earlier)
    if native.keys() != prior.keys() or any(r.keys() != prior[k].keys() for k, r in native.items()):
        raise ValueError("Unexpected replay roster")
    exact = sum(all(row["original"].get(k) == v for k, v in prior[person][run].items())
                for person, d in native.items() for run, row in d.items())
    if exact != sum(map(len, prior.values())):
        raise ValueError("Original measurement replay mismatch")
    if (study == "valladolid") != bool(corrected):
        raise ValueError("Only Valladolid requires a second input tier")
    second = read(root / "corrected-panel.json", corrected) if corrected else None
    result = compare(native, second, antwerp=study == "antwerp")
    result.update(original_lock=earlier, native_lock=digest, corrected_lock=corrected, exact_replays=exact)
    seal(root / (study + "-mechanisms.json"), result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("study", choices=["valladolid", "antwerp", "nearest"])
    cli.add_argument("digest")
    cli.add_argument("original")
    cli.add_argument("--corrected")
    args = cli.parse_args()
    run(args.root, args.study, args.digest, args.original, args.corrected)
