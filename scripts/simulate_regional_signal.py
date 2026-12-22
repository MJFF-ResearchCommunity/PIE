"""Execute the locked regional signal study using only synthetic inputs."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import solve

from collect_icv_repeats import seal
from pie.imaging import regional_phantom as phantom
from pie.imaging.regional_relaxometry import fit_regional_water
from pie.imaging.regional_signal import (
    UnresolvedRegion, backus_gilbert, fixed_region_weights, fractional_weights,
    reconstruction_weights, tissue_weights, trilinear_rows,
)
from pie.imaging.regional_evidence import analyze

PLAN = "683540bc2e7033633eaaa2ed3c7493995d2db0094dcf6ca717126f006578ed03"


def measurements(data, echoes, sigma, reference, *, predicted=False):
    """Fit separately for each intervention. Compare to truth only after fitting."""
    b, g = phantom.encoding()
    records = []
    for y, truth in zip(data, reference, strict=True):
        fit, reason = fit_regional_water(y, b, g, echoes, noise_sd=sigma)
        obs = None if predicted else y[0]
        item = dict(reason=reason)
        if fit is not None:
            if predicted:
                obs = fit.predicted90
            item.update(f90=fit.f90, f0=fit.f0, sd90=fit.sd90, sd0=fit.sd0,
                        tissue_ms=fit.t2_tissue, water_ms=fit.t2_water, boundary=fit.boundary)
        if obs is not None:
            item["signal"] = float(100*np.sqrt(np.mean((obs-truth)**2)))
        records.append(item)
    return records


def spatial_score(weights, readings, mixing, sd, reference, operator, target):
    if not np.isclose(weights.sum(), 1., rtol=0., atol=1.e-7):
        raise ValueError("Unnormalized spatial estimator")
    regional = (weights @ readings)[:, None, :]
    gain = np.linalg.norm(weights)
    fractions = weights @ mixing
    # Signed estimates can cancel neighboring signals. Report both the net
    # response to each nuisance region and the total absolute weight outside.
    return dict(states=measurements(regional, [90.], sd*gain, reference),
                gain=float(gain), effective=float(gain**-2),
                cancellation=float(np.abs(weights).sum()-1.),
                target=float(fractions[:2].sum()),
                outside_mass=float(np.abs(weights) @ mixing[:, 2:].sum(1)),
                leakage=float(np.abs(fractions[2:].reshape(-1)).sum()),
                mismatch=float(np.linalg.norm(operator.T @ weights-target)))


def failed(reason):
    return {"states": [dict(reason=str(reason)) for _ in phantom.STATES]}


def digital_control(xyz, grid, tilted, weights, observations, operator):
    """Append interpolated copies, then remove exact redundancy in observation space."""
    idx = (tilted-grid[:3, 3]) @ np.linalg.inv(grid[:3, :3]).T
    valid = ((idx >= 0) & (idx <= np.array(phantom.SHAPE)-1)).all(1)
    interp = trilinear_rows(idx[valid], phantom.SHAPE)
    # A=[I;R] has a left inverse. The new operator is A H and its row span
    # equals that of H. Noise covariance is proportional to A A', not I.
    a = sparse.vstack((sparse.eye(len(xyz)), interp)).tocsr()
    dual = a @ solve((a.T @ a).toarray(), weights, assume_a="pos")
    expanded = a @ operator
    result = np.array([dual @ (a @ y) for y in observations])
    error = max(np.abs(result-weights @ observations).max(),
                np.abs(expanded.T @ dual-operator.T @ weights).max())
    if not valid.any() or error > 1.e-10:
        raise ValueError("Digital duplication changed the estimate")
    return dict(added_rows=int(valid.sum()), independent_added=0, maximum_error=float(error))


def trial(case, condition, position, family):
    scene = phantom.anatomy(case)
    estimate = phantom.estimated_geometry(scene, case, condition)
    channels = phantom.templates(estimate)
    t = fractional_weights(channels[:, 0])
    sd = phantom.SD[condition]
    reference = phantom.curves(scene, condition, 90.)[:, :2].mean(1)
    result = dict(case=case, condition=phantom.CONDITIONS[condition], position=position,
                  truth90=scene.fraction, truth0=phantom.fraction_at_zero(scene), methods={})
    methods = result["methods"]
    thick = family == "rotation"

    def design(view):
        return phantom.geometry(scene.phase, position, thick=thick, view=view)

    def acquire(view, index, echo=90., *, ideal=False):
        xyz, grid = design(view)
        keys = (case, 3, condition, position, int(thick), index)
        if ideal:
            mix = np.array([[.5, .5, 0., 0., 0., 0., 0.]])
        else:
            mix = phantom.render(scene, xyz, grid, condition, phantom.stream(*keys, 0))
        y = phantom.observe(phantom.curves(scene, condition, echo), mix,
                            sd/np.sqrt(12.) if ideal else sd, phantom.stream(*keys, 1+int(ideal)))
        return mix, y

    centers, grid = design("base")
    h = phantom.estimated_operator(centers, grid)
    x = h @ channels
    if family == "spatial":
        mix, y = acquire("base", 0)
        occ = phantom.occupancy(centers, grid, estimate)
        approaches = dict(fixed=lambda: fixed_region_weights(centers, occ, grid),
                          fractional=lambda: fractional_weights(x[:, 0]),
                          separate=lambda: tissue_weights(x),
                          bg=lambda: backus_gilbert(h, phantom.templates(estimate, shifted=True)))
        result["condition_number"] = float(np.linalg.cond(x))
        for key, solve_weights in approaches.items():
            try:
                w = solve_weights()
            except UnresolvedRegion as issue:
                methods[key] = failed(issue)
                continue
            methods[key] = spatial_score(w, y, mix, sd, reference, h, t)
    elif family == "rotation":
        mix, y = acquire("base", 0)
        w = reconstruction_weights(h, t)
        methods["single"] = spatial_score(w, y, mix, sd, reference, h, t)
        result["digital"] = digital_control(centers, grid, design("tilt_x")[0], w, y, h)
        for view in ("repeat", "shift", "tilt_x", "tilt_y"):
            # Common random numbers across designs, independent between stacks.
            other, second = acquire(view, 1)
            op = h if view == "repeat" else phantom.estimated_operator(*design(view))
            pair = sparse.vstack([h, op], format="csr")
            weights = reconstruction_weights(pair, t)
            methods[view] = spatial_score(weights, np.concatenate([y, second], axis=1),
                                          np.vstack([mix, other]), sd, reference, pair, t)
    elif family == "echo":
        for ideal in (False, True):
            for key, echoes in (("fixed_te", [90., 90.]), ("variable_te", [65., 115.])):
                name = ("ideal_" if ideal else "")+key
                try:
                    w = np.ones(1) if ideal else tissue_weights(x)
                except UnresolvedRegion as issue:
                    methods[name] = failed(issue)
                    continue
                pair = np.stack([w @ acquire("base", j, te, ideal=ideal)[1]
                                 for j, te in enumerate(echoes)], axis=1)
                scale = sd/np.sqrt(12.) if ideal else sd*np.linalg.norm(w)
                methods[name] = dict(states=measurements(pair, echoes, scale, reference,
                                                          predicted=True))
    else:
        raise ValueError("Unknown study")
    return result


def run(out, family):
    if sha256((out/"release/registration/plan.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Incorrect plan")
    rows = []
    for i in range(48):
        for k in range(3):
            for pos in range(2):
                rows.append(trial(i, k, pos, family))
        if (i+1) % 8 == 0:
            print(family, i+1, flush=True)
    seal(out/(family+"_records.json"), rows)
    seal(out/(family+".json"), analyze(rows, family))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("family", choices=("spatial", "rotation", "echo"))
    run(**vars(parser.parse_args()))
