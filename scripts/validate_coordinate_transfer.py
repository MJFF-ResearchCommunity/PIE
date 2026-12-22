"""Evaluate physical frame transfer and acquisition order with locked inputs."""
import argparse
from pathlib import Path

from collect_icv_repeats import seal
from coordinate_inputs import pairs
from pie.imaging.coordinate_evidence import observed_summary, simulation_summary
from pie.imaging.coordinate_observations import evaluate_pair
from pie.imaging.pose_phantom import simulate_pair
from recover_coordinate_motion import verify_plan


def run(out, *, simulation=False, inputs=None):
    verify_plan(out)
    if not simulation and inputs is None:
        raise ValueError("Choose at least one panel")
    if simulation:
        scenes = [simulate_pair(i) for i in range(100)]
        seal(out / "pose_records.json", scenes)
        seal(out / "pose.json", simulation_summary(scenes))
    if inputs is not None:
        reports = {}
        for panel in ("later", "scanner"):
            rows = []
            for i, (a, b) in enumerate(pairs(out, inputs, panel)):
                rows.append(evaluate_pair(a, b))
                print(panel, "checked pair", i+1, flush=True)
            seal(out / (panel+"_records.json"), rows)
            reports[panel] = observed_summary(rows, panel)
        seal(out / "observed.json", reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--inputs", nargs=5, type=Path,
                        metavar=("VISITS", "LATER", "SCHEDULE", "TRANSFER", "ORIGINAL"))
    parser.add_argument("--simulation", action="store_true")
    run(**vars(parser.parse_args()))
