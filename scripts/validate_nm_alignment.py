"""Run the locked USC alignment audit on local files. Report aggregates only."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path
import sys

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.nm_repeat_qc import check_repeat_alignment


def measure(pair):
    try:
        return check_repeat_alignment(pair)
    except (RuntimeError, ValueError) as exc:
        return {"issue": type(exc).__name__}


def run(root):
    raw = (root / "manifest-nm.json").read_bytes()
    if sha256(raw).hexdigest() != "ce7d201a2adf4efb716540f7a7ef7d3f4d26a268008a05e5aeff029f8577d035":
        raise ValueError("Inventory changed")
    pairs = {}
    for key, (size, checksum) in json.loads(raw).items():
        if "_run-" not in key:
            continue
        path = root / key
        if path.stat().st_size != size or md5(path.read_bytes()).hexdigest() != checksum:
            raise ValueError("Unexpected input")
        if key.endswith(".nii.gz"):
            pairs.setdefault(path.parents[1].name, []).append(path)
    if len(pairs) != 22 or any(len(p) != 2 for p in pairs.values()):
        raise ValueError("Missing scheduled pairs")
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(measure, pairs.values()))
    seal(root / "nm-audit.json", rows)
    good = [r for r in rows if "issue" not in r]
    results = dict(n=len(rows), measurable=len(good),
                   missing_ids=sum(r["missing_identity"] for r in good),
                   control=sum(r["control_mm"] <= .5 for r in good),
                   consistency=sum(r["roundtrip_mm"] <= 1 and r["in_bounds"] >= 24 for r in good))
    for k in ("control_mm", "roundtrip_mm"):
        vals = [r[k] for r in good]
        if vals:
            results[k] = dict(median=float(np.median(vals)), maximum=max(vals))
    results["passed"] = min(results["control"], results["consistency"]) >= 20
    return results


if __name__ == "__main__":
    base = Path(sys.argv[1])
    seal(base / "nm-results.json", run(base))
