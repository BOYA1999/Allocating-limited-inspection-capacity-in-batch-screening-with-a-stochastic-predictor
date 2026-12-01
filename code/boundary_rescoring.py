"""Compare uniform and boundary-only rescoring at fixed slots or a shared budget."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def evaluate(scores, quota, labels, groups, family_weights):
    decisions = scores >= 0.5
    selected = np.argsort(np.abs(scores - 0.5), axis=1, kind="stable")[:, :quota]
    np.put_along_axis(decisions, selected, labels[selected], axis=1)
    false_rejects = (labels & ~decisions).mean(axis=0)
    false_accepts = (~labels & decisions).mean(axis=0)
    counts = np.column_stack([labels, ~labels, false_rejects, false_accepts])
    by_family = np.column_stack([np.bincount(groups, weights=x) for x in counts.T])
    sampled = family_weights @ by_family
    boot = 50 * (sampled[:, 2] / sampled[:, 0] + sampled[:, 3] / sampled[:, 1])
    error = 50 * (false_rejects.sum() / labels.sum() + false_accepts.sum() / (~labels).sum())
    return error, false_rejects.sum(), false_accepts.sum(), boot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root
    with np.load(root / "results/formal_partitions.npz") as source:
        labels = source["y"].astype(bool)
        families, groups = np.unique(source["scaffold"], return_inverse=True)
    draws = np.load(root / "results/formal_draws.npy")
    n = len(labels)
    first = draws[..., 0].reshape(-1, n)
    four = draws[..., :4].mean(axis=-1).reshape(-1, n)
    quota = round(0.10 * n)
    rescore = np.argsort(np.abs(first - 0.5), axis=1, kind="stable")[:, :quota]
    mixed = first.copy()
    np.put_along_axis(mixed, rescore, np.take_along_axis(four, rescore, axis=1), axis=1)
    family_weights = np.random.default_rng(20261126).multinomial(
        len(families), np.full(len(families), 1 / len(families)), size=1000
    )
    reference, _, _, ref_boot = evaluate(first, quota, labels, groups, family_weights)
    strategies = [("one_call", first, n), ("four_boundary", mixed, n + 3 * quota),
                  ("four_every_item", four, 4 * n)]
    rows = []
    for ratio in (25, 50, 100, 250, 1000):
        budget = n + ratio * quota
        for strategy, scores, calls in strategies:
            for design in ("fixed_slots", "common_budget"):
                checks = quota if design == "fixed_slots" else (budget - calls) // ratio
                row = dict(check_to_call_price=ratio, strategy=strategy, design=design,
                           total_calls=calls, feasible=checks >= 0)
                if checks >= 0:
                    risk, fn, fp, boot = evaluate(scores, checks, labels, groups, family_weights)
                    lo, hi = np.quantile(boot - ref_boot, [0.025, 0.975])
                    row.update(checks=checks, mean_false_rejects=fn, mean_false_accepts=fp,
                               balanced_error_pct=risk, delta_vs_one_call_pp=risk-reference,
                               lower_95_pp=lo, upper_95_pp=hi)
                rows.append(row)
    output = root / "results/external_review/boundary_rescoring.csv"
    output.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    main()
