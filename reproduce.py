"""Run the computational reproduction from public inputs."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

from download_data import ensure_inputs

ROOT = Path(__file__).resolve().parent
PREPARE = (
    ("make_split.py",),
    ("make_features.py",),
    ("make_partitions.py",),
)
FULL = (
    ("train_models.py",),
    ("analyze_predictions.py",),
    ("confirm_holdout.py",),
    ("replay_policies.py",),
    ("nested_sensitivity.py",),
    ("nested_crossfit.py",),
    ("analyze_holdout.py",),
    ("endpoint_sensitivity.py",),
    ("endpoint_seeds.py",),
    ("analyze_capacity.py",),
    ("check_structure_overlap.py",),
    ("compare_designs.py",),
    ("analyze_budget_families.py",),
    ("external_replay.py",),
    ("cost_crossover.py", "--output", "results/replay/cost_crossover.json"),
    ("external_review_analysis.py", "--validation", "results/validation"),
    ("boundary_rescoring.py",),
    ("stage_calibration.py", "--validation", "results/validation"),
)
ANALYSIS = (
    ("replay_policies.py",),
    ("analyze_holdout.py", "--reuse-draws"),
    ("analyze_capacity.py",),
    ("check_structure_overlap.py",),
    ("compare_designs.py",),
    ("analyze_budget_families.py",),
    ("endpoint_seeds.py", "--summarize-only"),
    ("cost_crossover.py", "--output", "results/replay/cost_crossover.json"),
    ("external_review_analysis.py", "--validation", "results/validation"),
    ("boundary_rescoring.py",),
    ("stage_calibration.py", "--validation", "results/validation"),
)


def verify_source():
    entries = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    mismatches = []
    for entry in entries:
        expected, relative = entry.split("  ", 1)
        target = ROOT / relative
        if not target.is_file() or sha256(target.read_bytes()).hexdigest() != expected:
            mismatches.append(relative)
    if mismatches:
        raise RuntimeError("Source files differ from the distributed snapshot: " + ", ".join(mismatches))
    print(f"Verified {len(entries)} source and configuration files.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--analysis-only", action="store_true")
    mode.add_argument("--list", action="store_true", help="Print the full execution sequence without running it.")
    args = parser.parse_args()
    if args.list:
        print("python download_data.py")
        for step in PREPARE + FULL:
            print("python code/" + " ".join(step))
        return
    verify_source()
    if args.verify_only:
        return
    ensure_inputs(ROOT)
    if args.analysis_only:
        required = (
            "formal_draws.npy", "formal_partitions.npz", "formal_test.json",
            "validation/holdout_draws.npz", "validation/nested_all_item_scores.csv.gz",
            "sensitivity/endpoint_seeds/20261126/endpoint_items.csv",
            "sensitivity/endpoint_seeds/20261127/endpoint_items.csv",
            "sensitivity/endpoint_seeds/20261128/endpoint_items.csv",
        )
        missing = [name for name in required if not (ROOT / "results" / name).is_file()]
        if missing:
            parser.error("Run the full sequence first; missing generated inputs: " + ", ".join(missing))
        steps = ANALYSIS
    else:
        steps = PREPARE if args.prepare_only else PREPARE + FULL
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    for step in steps:
        print("Running " + " ".join(step), flush=True)
        subprocess.run([sys.executable, str(ROOT / "code" / step[0]), *step[1:]],
                       cwd=ROOT, env=environment, check=True)
    print("Completed computational steps. Generated files are in results/.")


if __name__ == "__main__":
    main()
