"""Locked contrast-enhanced T1 challenge. Keep individual study files private."""
import argparse
from dataclasses import asdict
from hashlib import md5, sha256
from io import BytesIO
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import binomtest

from adult_motion_inputs import PLANES, check_header, read_lock
from calibrate_clinical_motion import checked, groups
from collect_icv_repeats import seal
from pie.imaging.motion_calibration import calibrate_review
from pie.imaging.motion_challenge import acquisition_spread, challenge_summary, translate_lines
from validate_motion_artifacts import SELECTION as WEST_CHINA

SELECTION = "3ada834610b58261a09a08d9c5c7e14e6557a440d265323e5acd93599529d1c2"
PRIOR_FILES = "36701f96f3f48f80af96e5a422e2befe8d8c5d92481c5b9f24e7564aa6f004d4"
SCORES = ("local", "global_native")
CONDITIONS = ("original", "large", "small", "constant")


def subjects(root):
    rows = read_lock(root / "selection.json", SELECTION)
    ordered = sorted(rows)
    if (len(rows) != 150 or len({v["patient"] for v in rows.values()}) != 150
            or [rows[k]["split"] for k in ordered] != ["calibration"]*60 + ["test"]*90):
        raise ValueError("Invalid cohort")
    return {k: rows[k] for k in ordered}


def load_planes(root, tag, row):
    import pydicom

    images, positions, instances = {}, {}, set()
    spacing = [0.41015625, 0.41015625, 1.5]
    for key, (size, etag) in row["files"].items():
        raw = (root / "dicom" / tag / Path(key).name).read_bytes()
        if len(raw) != size or md5(raw).hexdigest() != etag:
            raise ValueError("Changed DICOM")
        ds = pydicom.dcmread(BytesIO(raw))
        head = check_header(ds, row)
        if (head != row["header"] or head["phase"] != "ROW" or head["spacing"] != spacing
                or head["sequence"] != "*fl3d1" or (head["tr"], head["te"]) != (11., 4.76)
                or not np.allclose(ds.ImageOrientationPatient, [1, 0, 0, 0, 1, 0], atol=.001)
                or float(ds.get("RescaleIntercept", 0)) != 0 or float(ds.get("RescaleSlope", 1)) != 1
                or ds.PhotometricInterpretation != "MONOCHROME2"):
            raise ValueError("Different acquisition geometry or scaling")
        n = int(ds.InstanceNumber)
        instances.add(ds.SOPInstanceUID)
        images[n] = ds.pixel_array
        positions[n] = np.array(ds.ImagePositionPatient, dtype=float)
    if tuple(sorted(images)) != PLANES or len(instances) != len(PLANES):
        raise ValueError("Unexpected plane selection")
    if not np.allclose(np.diff([positions[n] for n in PLANES], axis=0), [0, 0, 10.5], atol=.01):
        raise ValueError("Different slice geometry")
    return [images[n] for n in PLANES], spacing[:2]


def trajectory(tag, lines):
    """Unit peak displacement. Six non-periodic transitions with random directions."""
    seed = int(sha256(("PIE/v1/steps/" + tag).encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)
    edges = np.sort(rng.choice(np.arange(1, lines), 6, replace=False))
    steps = np.vstack([np.zeros(2), rng.standard_normal((6, 2))])
    steps /= np.linalg.norm(steps, axis=1).max()
    return np.repeat(steps, np.diff(np.r_[0, edges, lines]), axis=0)


def intensities(data, spacing, tag, condition):
    if condition == "original":
        return data
    lines = data[0].shape[1]
    if condition == "constant":
        steps = np.tile([5*spacing[0], 0.], (lines, 1))
    else:
        steps = trajectory(tag, lines) * {"large": 3., "small": .75}[condition]
    return [translate_lines(plane, spacing, steps, phase_axis=1) for plane in data]


def measure(root, split, prior):
    seen = set()
    result = {}
    if prior:
        seen.update(d for row in prior.values() for d in row["hashes"])
    for tag, row in subjects(root).items():
        if row["split"] != split:
            continue
        data, spacing = load_planes(root, tag, row)
        hashes = [sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest() for x in data]
        if len(set(hashes)) != len(PLANES) or seen.intersection(hashes):
            raise ValueError("Plane reuse in evaluation or calibration")
        seen.update(hashes)
        measured = {}
        for variant in (CONDITIONS if split == "test" else ("original",)):
            planes = intensities(data, spacing, tag, variant)
            try:
                measured[variant] = asdict(acquisition_spread(planes, spacing))
            except ValueError as exc:
                measured[variant] = {"issue": str(exc)}
        result[tag] = dict(hashes=hashes, values=measured)
        if len(result) % 10 == 0:
            print(len(result), split, flush=True)
    return result


def threshold(rows, score):
    keys = sorted(rows)
    if len(keys) != 60:
        raise ValueError("Expected all calibration people")
    values = [rows[k]["values"]["original"].get(score) for k in keys]
    if None in values:
        return None
    return calibrate_review(values, keys, protocol="VS-SEG/Avanto/fl3d1/v1/" + score)


def rule_info(rule):
    if rule is None:
        return None
    return {k: v for k, v in asdict(rule).items() if not k.startswith("_")}


def fit(root):
    rows = measure(root, "calibration", None)
    rules = {k: rule_info(threshold(rows, k)) for k in SCORES}
    seal(root / "reference.json", dict(rows=rows, rules=rules))


def predict(root, ref):
    if set(ref["rows"]) != {k for k, row in subjects(root).items() if row["split"] == "calibration"}:
        raise ValueError("Calibration membership changed")
    rules = {score: threshold(ref["rows"], score) for score in SCORES}
    if ref["rules"] != {k: rule_info(rule) for k, rule in rules.items()}:
        raise ValueError("Calibration changed")
    results = measure(root, "test", ref["rows"])
    for tag, row in results.items():
        for values in row["values"].values():
            for name, rule in rules.items():
                if name in values and rule is not None:
                    values[name + "_flag"] = int(rule.apply(
                        [values[name]], [tag], protocol="VS-SEG/Avanto/fl3d1/v1/" + name)[0])
    seal(root / "test.json", results)


def prior_study(folder):
    rows = read_lock(folder / "selection.json", WEST_CHINA)
    return {k: r for k, r in rows.items() if r["seq"] == "T1ce" and r["split"] == "test"}


def prior_predict(root, folder):
    files = read_lock(folder / "files.json", PRIOR_FILES)
    measured = {}
    for group, keys in groups(prior_study(folder)).items():
        scans = []
        for key in keys:
            path = folder / "slices" / (key + ".nii.gz")
            checked(path, files[key])
            image = nib.load(path)
            x = np.asarray(image.dataobj).squeeze()
            steps = np.linalg.norm(image.affine[:3, :2], axis=0)
            if scans and not np.allclose(steps, spacing):
                raise ValueError("Mixed spacing")
            spacing = steps
            scans.append(np.maximum(x, 0))
        try:
            measured[group] = asdict(acquisition_spread(scans, spacing))
        except ValueError as exc:
            measured[group] = {"issue": str(exc)}
    seal(root / "clinical.json", measured)


def prior_score(folder, measured):
    rows = prior_study(folder)
    pairs = {}
    for group, keys in groups(rows).items():
        row = rows[keys[0]]
        key = (row["person"], int(row["role"]))
        if key in pairs:
            raise ValueError("Duplicate role")
        pairs[key] = measured[group]
    people = sorted({person for person, _ in pairs})
    if len(people) != 21 or len(pairs) != 42 or len(measured) != 42:
        raise ValueError("Changed prior cohort")
    out = {}
    for score in SCORES:
        deltas = [pairs[p, 1][score] - pairs[p, 0][score] for p in people
                  if score in pairs[p, 0] and score in pairs[p, 1]]
        wins = sum(x > 0 for x in deltas)
        n = len(deltas)
        ties = deltas.count(0)
        out[score] = dict(expected=21, complete=n, higher=wins, ties=ties,
                          sign_p=binomtest(wins, n-ties, alternative="greater").pvalue if n > ties else 1.)
    return out


def evaluate(rows, score, challenge):
    pairs = []
    for tag, row in sorted(rows.items()):
        for i, condition in enumerate(("original", challenge)):
            values = row["values"][condition]
            flag = values.get(score + "_flag")
            pairs.append(dict(person=tag, perturbed=i, flag=flag if flag is not None else np.nan,
                              score=values[score] if flag is not None else np.nan))
    return challenge_summary(pairs, expected=90, seed=20261219)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("fit", "predict", "prior", "report"))
    parser.add_argument("--previous", type=Path)
    for field in ("reference", "clinical", "test"):
        parser.add_argument("--" + field)
    args = parser.parse_args()
    root = args.root
    if args.stage == "fit":
        fit(root)
    elif args.stage == "prior":
        prior_predict(root, args.previous)
    else:
        ref = read_lock(root / "reference.json", args.reference)
        if args.stage == "predict":
            predict(root, ref)
        else:
            held = read_lock(root / "test.json", args.test)
            if set(held) != {k for k, r in subjects(root).items() if r["split"] == "test"}:
                raise ValueError("Changed test membership")
            old = read_lock(root / "clinical.json", args.clinical)
            report = dict(calibration=ref["rules"], prior_reanalysis=prior_score(args.previous, old),
                          challenges={name: {c: evaluate(held, name, c) for c in CONDITIONS[1:]}
                                      for name in SCORES})
            seal(root / "results.json", report)


if __name__ == "__main__":
    main()
