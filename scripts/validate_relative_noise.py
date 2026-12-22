"""Compare held-session prediction of image-unit noise and relative image quality."""
import argparse
import json
from pathlib import Path

import numpy as np

from collect_icv_repeats import digest, seal
from pie.imaging.acquisition_noise import (
    block_summary, check_linkage, evaluate_sessions, relative_signal,
)

PLAN = "fd851b5b6734785ee7e669dbddc4d9580015946c4b9bc5365bd09f20609a5f53"
INPUT = "dc41cd5f56ab7794a495ad981347030a5e4632f9b962f39f23c1bfb4752c33e8"


def run(out):
    path = out/"blocks_records.json"
    if digest(out/"scale.md") != PLAN or digest(path) != INPUT:
        raise ValueError("Unrecognized analysis plan or blocks")
    rows = json.loads(path.read_bytes())["rows"]
    s = np.repeat(np.arange(1, 19), 4)
    if [(r["session"], r["index"]) for r in rows] != list(zip(s, range(1, 73))):
        raise ValueError("Unaligned blocks")
    protocol = (s[::4] > 8).astype(int)
    first = [r["means"][0] for r in rows]
    median = [np.median(r["means"]) for r in rows]
    index = [r["index_value"] for r in rows]
    snr = [r["median_snr"] for r in rows]
    report = dict(signal=block_summary(first, s), shared=check_linkage(first, index, s),
                  range_ratio=block_summary(index, s)["within"]/block_summary(snr, s)["within"])
    detail = {}
    for endpoint, target in (("relative", snr), ("units", index)):
        report[endpoint], detail[endpoint] = {}, {}
        for name in ("baseline", "spectral"):
            x = np.array([r[name] for r in rows])
            if endpoint == "relative":
                x = relative_signal(median, x)
            score, predictions = evaluate_sessions(np.reshape(target, (18, 4)), x.reshape(18, 4), protocol)
            report[endpoint][name] = score
            detail[endpoint][name] = predictions
    seal(out/"scale_records.json", dict(inputs=dict(blocks=INPUT, plan=PLAN), rows=detail))
    seal(out/"scale.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
