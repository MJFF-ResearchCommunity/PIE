"""Run locked free-water measurements, simulations and participant comparisons."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from collect_icv_repeats import seal
from measure_diffusion_repeats import gradients, templates, uncompressed
from pie.imaging.diffusion_repeats import bilateral_fraction, fit_counts, posterior_samples
from pie.imaging.freewater_qc import fit_multishell_checked
from pie.imaging.repeat_diffusion import repeat_gradients
from pie.imaging.robust_water import fit_robust_water
from pie.imaging.water_agreement import coverage_audit, water_agreement

DIGESTS = {"later": "48877a4a9ec4ccc61168de3bf5ed937faaf1a720fe2c43f8ce714322a144ecdd",
           "oxford": "e4a9d370047a721d012f7f7242955b31a408b6df729ddee4a0d36ce17831cc16"}
VISITS = {"later": ("003", "004", "005", "006"), "oxford": ("OXF1PRI001", "OXF2PRI001")}
METHODS = ("dipy", "robust", "linear")


def panel(root, study, *, layout_only=False):
    raw = (root / f"manifest-{study}.json").read_bytes()
    if sha256(raw).hexdigest() != DIGESTS[study]:
        raise ValueError("Changed panel")
    paths = {}
    for key, (size, checksum) in json.loads(raw).items():
        path = root / key
        if not (layout_only and key.endswith(".nii.gz")):
            if path.stat().st_size != size or md5(path.read_bytes()).hexdigest() != checksum:
                raise ValueError("Incomplete acquisition")
        if key.endswith(".bval"):
            visit = key.split("/")[2][4:]
            index = (key.split("/")[1], visit[-3:] if study == "later" else visit)
            if index in paths:
                raise ValueError("Ambiguous acquisition")
            paths[index] = path.with_suffix("")
    validate(set(paths), study)
    return paths


def validate(keys, study):
    subjects = {person for person, _ in keys}
    if len(subjects) != (9 if study == "later" else 11) or keys != {
            (person, visit) for person in subjects for visit in VISITS[study]}:
        raise ValueError("Incomplete scheduled panel")


def estimate(signal, b, v):
    zeros, unit, _ = repeat_gradients((1, 1, 1, len(b)), b, v, nominal=True)
    original = fit_multishell_checked(signal, zeros, unit)
    original["counts"] = fit_counts(signal, zeros, original)
    return dict(dipy=original, robust=fit_robust_water(signal, b, v),
                linear=fit_robust_water(signal, b, v, loss="linear"))


def scan(item):
    root, prefix = item
    b, v = gradients(prefix)
    with uncompressed(root, prefix) as image:
        zeros, unit, changes = repeat_gradients(image.shape, b, v, nominal=True)
        qc, samples = posterior_samples(image, zeros, unit, template=nib.load(root / "T2w.nii.gz"),
                                        template_mask=nib.load(root / "desc-brain_mask.nii.gz"))
    report = dict(placement=qc["issue"], dice=qc["dice"], nominal_count=changes)
    if samples is None:
        return report
    y, _, _, side, _ = samples
    for name, fit in estimate(y, b, v).items():
        region = bilateral_fraction(fit["f"], fit["physical"], side)
        report[name] = dict(value=region["mean"], counts=fit["counts"], valid=region["valid"],
                            total=region["total"])
    return report


def measure(root, study, jobs):
    templates(root)
    paths = panel(root, study)
    out = {}
    with ProcessPoolExecutor(jobs) as pool:
        for i, (key, result) in enumerate(zip(paths, pool.map(scan, [(root, p) for p in paths.values()]),
                                                strict=True), 1):
            out.setdefault(key[0], {})[key[1]] = result
            print(i, "/", len(paths), flush=True)
    seal(root / f"{study}-visits.json", out)


def score(root, study):
    data = json.loads((root / f"{study}-visits.json").read_text())
    validate({(s, v) for s in data for v in data[s]}, study)
    visits = [r for person in data.values() for r in person.values()]
    arrays, counts = {}, {}
    for name in METHODS:
        x = [[person[k].get(name, {}).get("value") for k in VISITS[study]] for person in data.values()]
        arrays[name] = np.asarray(x, float).reshape(len(data), -1, 2)
        counts[name] = dict(sum((Counter(v.get(name, {}).get("counts", {})) for v in visits), Counter()))
    return dict(results=water_agreement(arrays), counts=counts, scans=len(visits),
                placement_failures=sum(bool(v["placement"]) for v in visits),
                nominal_changes=sum(v["nominal_count"] for v in visits))


def coverage(root, study):
    """Post hoc audit of the sealed visit reports. No refitting or rescoring."""
    data = json.loads((root / f"{study}-visits.json").read_text())
    validate({(s, v) for s in data for v in data[s]}, study)
    placed = [v for scans in data.values() for v in scans.values() if not v["placement"]]
    return {name: coverage_audit(v[name] for v in placed) for name in METHODS}


def synthetic_block(b, v, rng):
    """Generate from analytic diagonal tensors, independently of the fitter."""
    g = v.copy()
    g[:, b > 0] /= np.linalg.norm(g[:, b > 0], axis=0)
    g[:, b == 0] = 0
    signals, info = [], []
    for diagonal in ((.6, .8, 1.2), (.4, .5, 1.5)):
        tissue = np.exp(-b * np.sum(np.asarray(diagonal)[:, None] * g**2, axis=0) / 1000)
        for f in (.1, .3, .5):
            truth = 1000 * ((1 - f) * tissue + f * np.exp(-.003 * b))
            real, imag = rng.normal(0., 25., (2, 16, len(b)))
            clean = np.hypot(truth + real, imag)
            spoiled = clean.copy()
            for row in spoiled:
                row[rng.choice(np.flatnonzero(b > 50), 5, replace=False)] *= .25
            signals.extend([truth, *clean, *spoiled])
            info.extend([("noiseless", f)] + [("noise", f)] * 16 + [("dropout", f)] * 16)
    return np.stack(signals), info


def simulate_one(job):
    b, v, signals, info = job
    fits = estimate(signals, b, v)
    return [(case, truth, {k: float(fit["f"][i]) if fit["physical"][i] else None
                            for k, fit in fits.items()}) for i, (case, truth) in enumerate(info)]


def simulation_summary(records):
    def summarise(rows):
        result = {}
        for method in METHODS:
            delta = np.array([r[2][method] - r[1] for r in rows if r[2][method] is not None])
            result[method] = dict(n=len(rows), valid=len(delta),
                                  bias=float(delta.mean()) if len(delta) else None,
                                  mae=float(np.abs(delta).mean()) if len(delta) else None,
                                  maximum=float(np.abs(delta).max()) if len(delta) else None)
        return result
    result = {}
    for case in ("noiseless", "noise", "dropout"):
        rows = [r for r in records if r[0] == case]
        common = [r for r in rows if all(r[2][k] is not None for k in ("dipy", "robust"))]
        result[case] = dict(all=summarise(rows), shared=summarise(common),
                            fractions={str(f): summarise([r for r in rows if r[1] == f]) for f in (.1, .3, .5)})
    exact = result["noiseless"]["all"]["robust"]
    noise = result["noise"]["all"]
    contaminated = result["dropout"]["shared"]
    def coverage(case):
        r = result[case]["all"]["robust"]
        return r["valid"] >= .95 * r["n"]
    result["passed"] = bool(
        exact["valid"] == exact["n"] and exact["maximum"] <= 1e-4 and coverage("noise")
        and coverage("dropout") and noise["dipy"]["valid"] and contaminated["robust"]["valid"]
        and noise["robust"]["mae"] <= noise["dipy"]["mae"] + .005
        and contaminated["robust"]["mae"] < contaminated["dipy"]["mae"])
    return result


def simulate(root, jobs):
    rng = np.random.default_rng(20261220)
    tasks = []
    for (_, visit), prefix in panel(root, "later", layout_only=True).items():
        if visit == "003":
            b, v = gradients(prefix)
            tasks.append((b, v, *synthetic_block(b, v, rng)))
    with ProcessPoolExecutor(jobs) as pool:
        records = [r for block in pool.map(simulate_one, tasks) for r in block]
    seal(root / "simulation.json", simulation_summary(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("simulate", "measure", "score", "coverage"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.stage == "simulate":
        simulate(args.root, args.jobs)
    elif args.stage == "coverage":
        seal(args.root / "coverage.json", {s: coverage(args.root, s) for s in DIGESTS})
    elif args.stage == "measure":
        for study in DIGESTS:
            measure(args.root, study, args.jobs)
    else:
        for study in DIGESTS:
            seal(args.root / f"{study}-results.json", score(args.root, study))
