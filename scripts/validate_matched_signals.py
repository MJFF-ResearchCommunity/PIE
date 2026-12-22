"""Compare baseline-relative and baseline-independent matched signal changes."""
import argparse
from pathlib import Path

import numpy as np

from collect_icv_repeats import seal
from pie.imaging.water_diagnostics import matched_signal_change, rank_sensitivity
from prepare_nigral_support import checked
from prepare_paired_dwi import signature
from prepare_water_fields import LOCK
from validate_scanner_diagnostics import read
from validate_water_sources import PAIRS, _table


def summarize(rows, *, include_largest=False):
    result = {}
    for group in ("full", "shared"):
        change = np.diff(np.asarray([r[group] for r in rows], float), axis=1).ravel()*100
        contrasts = {}
        for key in ("low", "high", "level", "ratio"):
            signal = np.asarray([r["signal"].get(key) for r in rows], float)
            contrasts[key] = dict(signed=rank_sensitivity(signal, change),
                                  absolute=rank_sensitivity(abs(signal), abs(change)))
        result[group] = contrasts
    result.update(scheduled=len(rows), available=sum(r["signal"].get("level") is not None for r in rows))
    if include_largest:
        original, matched = (np.diff(np.asarray([r[k] for r in rows], float), axis=1).ravel()*100
                             for k in ("full", "shared"))
        j = int(np.argmax(abs(original)))
        result["largest"] = dict(original=float(original[j]), matched=float(matched[j]),
                                 remainder=float(original[j]-matched[j]))
    return result


def run(out, prior):
    inputs = checked(out / "scanner_inputs.json", "04bce62535c3cada5e446845b1e6213db775aacec865888a2f4de25ab0490158")
    probes = checked(out / "probe_records.json", "4b38f15d68c3356c252cf53e9ad9a98e9ab16e83cdb28e3d6b6e4527f205d234")
    prepared = checked(prior / "prepared_antwerp.json", LOCK)
    fits = checked(prior / "fits_antwerp.json", "2bee63ba7584164d19eff38f4cc7e9f90d7866a141d1f7ba96bbc528cbbc8cf5")
    matches = checked(prior / "matches_antwerp.json", "828dbe04d9cb69f6aa4b9d73219e83558342c445671581e421fa06b423e5ac19")
    full = _table(fits, "atlas", "full", "weaker")
    included = {r["index"]//4 for r in inputs}
    if len(included) != 10:
        raise ValueError("Changed corrected panel")
    records, results = {}, {}
    for name in ("prisma", "skyra"):
        corrected = []
        for j, p in enumerate(probes):
            if p["scanner"].lower() != name:
                continue
            scans = [read(out, r) for r in inputs[2*j:2*j+2]]
            for s in scans:
                s["b"] = s["schedule"][s["idx"]]
            signal = matched_signal_change(*scans, p["transform"])
            if sum(signal["total"]) != p["count"]:
                raise ValueError("Corrected matches changed")
            corrected.append(dict(full=[r["mean"] for r in p["estimate"]],
                                  shared=p["matched"]["location"], signal=signal))
        raw = []
        for person, match in enumerate(matches[name]):
            ids = [4*person+k for k in PAIRS[name]]
            data = []
            for i in ids:
                path = prior / "antwerp" / f"{i}.npz"
                if signature(path) != prepared[i]["digest"]:
                    raise ValueError("Unexpected original samples")
                with np.load(path, allow_pickle=False) as a:
                    data.append({k: a[k] for k in ("coords", "side", "affine", "y", "b")})
            region = match["regions"].get("atlas")
            signal, shared = {}, [None, None]
            if region is not None:
                signal = matched_signal_change(*data, match["transform"])
                if sum(signal["total"]) != region["matched"]:
                    raise ValueError("Original matches changed")
                shared = region["shared"]
            raw.append(dict(full=[float(full[i]) if np.isfinite(full[i]) else None for i in ids],
                            shared=shared, signal=signal))
        other = [r for j, r in enumerate(raw) if j not in included]
        if len(other) != 28:
            raise ValueError("Expected 28 nonoverlapping participants")
        records[name] = dict(corrected=corrected, raw=raw)
        results[name] = dict(corrected=summarize(corrected, include_largest=True),
                             raw=summarize(raw), remaining=summarize(other))
    seal(out / "contrast_records.json", records)
    seal(out / "contrasts.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "prior"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
