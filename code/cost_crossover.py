"""Compute the fixed-list cost crossover from the published frozen-score replay.

Usage after running the public pipeline: python cost_crossover.py PATH_TO_REPOSITORY
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def crossover(root):
    results = root / "results"
    checked_counts = results / "replay/policy_runs.csv"
    from replay_policies import SEED, nearest_training_similarity, observer

    with np.load(results / "formal_partitions.npz") as frozen:
        folds = frozen["folds"]
        passed = frozen["y"].astype(bool)
        families, group = np.unique(frozen["scaffold"], return_inverse=True)
    dev_rows = np.load(results / "pilot_dev_index.npy")
    features = np.load(results / "pilot_X.npy", mmap_mode="r")[dev_rows]
    draws = np.load(results / "formal_draws.npy", mmap_mode="r")
    similarity = nearest_training_similarity(features, folds)
    old = pd.read_csv(checked_counts).query("quota_pct == 10").set_index(["partition", "seed", "policy"])
    quota = round(0.10 * len(passed))
    family_counts = np.zeros((len(families), 2, 2), dtype=np.int64)
    fits = 0
    for partition, fold in enumerate(folds):
        for seed, sequence in enumerate(draws[partition]):
            fits += 1
            score = sequence[:, :1].mean(axis=1)
            initially_released = score >= 0.5
            for column, method in enumerate(("basic", "full")):
                risk, _ = observer(score, np.zeros(len(passed)), similarity[partition], fold, passed, 1, method)
                selected = np.argsort(-risk, kind="stable")[:quota]
                released = initially_released.copy()
                released[selected] = passed[selected]
                reject, accept = passed & ~released, ~passed & released
                reference = old.loc[partition, seed, method + "1"]
                assert (quota, reject.sum(), accept.sum()) == (reference.checked, reference.fn, reference.fp)
                for error, mask in enumerate((reject, accept)):
                    family_counts[:, column, error] += np.bincount(group[mask], minlength=len(families))

    # Column 0 is the extra false rejections under the basic list.
    # Column 1 is the extra false acceptances under the full list.
    differences = family_counts[:, 0] - family_counts[:, 1]
    differences[:, 1] *= -1
    numerator, denominator = differences.sum(axis=0)
    assert numerator > 0 and denominator > 0
    rng = np.random.default_rng(SEED)
    total = 1000
    weights = np.stack([np.bincount(rng.integers(len(families), size=len(families)), minlength=len(families))
                        for _ in range(total)])
    num, den = (weights @ differences).T
    positive = ((num > 0) & (den > 0)) | ((num < 0) & (den < 0))
    nonunique = (num == 0) & (den == 0)
    roots = num[positive] / den[positive]
    interval = np.quantile(roots, [0.025, 0.975]) if roots.size else None
    return dict(items=len(passed), families=len(families), fits=fits, slots=quota,
                mean_residual_FN_FP=dict(zip(("basic", "full"), (family_counts.sum(axis=0)/fits).tolist())),
                crossing=float(numerator / denominator), resamples=total, seed=SEED,
                interval_type="paired family bootstrap percentile interval among unique positive crossings",
                percentile_95=interval.tolist() if interval is not None else None,
                full_cheaper_below_basic_cheaper_above=int(((num > 0) & (den > 0)).sum()),
                basic_cheaper_below_full_cheaper_above=int(((num < 0) & (den < 0)).sum()),
                no_unique_positive_crossing=int((~positive).sum()),
                identical_cost_at_all_penalties=int(nonunique.sum()),
                zero_denominator_with_different_intercepts=int(((den == 0) & ~nonunique).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        summary = json.dumps(crossover(args.root.resolve()), indent=2)
    if args.output:
        args.output.write_text(summary + "\n", encoding="utf-8")
    print(summary)
