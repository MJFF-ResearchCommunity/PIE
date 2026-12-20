"""Post hoc numerical audit of the same single-echo matrices."""
import json
from pathlib import Path
import sys

from collect_icv_repeats import seal
from pie.imaging.rest_audit import precision_profile


def profile(root):
    keys = json.loads((root / "manifest-rest.json").read_text())
    stats = [precision_profile(root / k, root / k.replace("mean_timeseries", "pearsoncorrelation_relmat"))
             for k in keys if k.endswith("timeseries.tsv")]
    return {key: (max if key.startswith("max") else sum)(s[key] for s in stats) for key in stats[0]}


if __name__ == "__main__":
    base = Path(sys.argv[1])
    seal(base / "precision.json", profile(base))
