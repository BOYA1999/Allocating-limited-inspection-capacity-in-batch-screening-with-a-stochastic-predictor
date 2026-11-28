"""Reproduce the illustrative fixed-budget and fixed-list comparisons in the design audit.

Development data only. The cost ratio of 100 is a scenario, not a measured price.
Run with the project Python environment from any directory.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "design_comparison"
REFERENCE_QUOTA = 163
CHECK_TO_CALL_COST = 100


def score_nearest(draws, labels, group, weights, calls, quota):
    n = len(labels)
    scores = draws[..., :calls].mean(axis=-1).reshape(-1, n)
    decisions = scores >= 0.5
    selected = np.argsort(np.abs(scores - 0.5), axis=1, kind="stable")[:, :quota]
    np.put_along_axis(decisions, selected, labels[selected], axis=1)
    fn = np.mean(labels & ~decisions, axis=0)
    fp = np.mean(~labels & decisions, axis=0)
    risk = 50 * (fn.sum() / labels.sum() + fp.sum() / (~labels).sum())
    counts = lambda values: np.bincount(group, weights=values)
    boot = 50 * ((weights @ counts(fn)) / (weights @ counts(labels)) +
                 (weights @ counts(fp)) / (weights @ counts(~labels)))
    return risk, fn.sum(), fp.sum(), boot


def family_retention():
    """A family is retained if at least one reference-pass member is advanced."""
    data = pd.read_csv(RESULTS / "validation" / "nested_all_item_scores.csv.gz")
    with np.load(RESULTS / "formal_partitions.npz") as frozen:
        data["family"] = frozen["scaffold"][data.dev_index]
        assert np.array_equal(data.reference, frozen["y"][data.dev_index])
    passing = data[data.reference == 1].copy()
    keys = ["partition", "seed_index", "family"]
    rows = []
    for label, mask in [("direct", "pooled_direct"), ("nearest", "pooled_nearest"),
                        ("basic_original", "pooled_basic_original"), ("basic_nested", "pooled_basic_nested")]:
        passing["advanced"] = passing.initial_pass | passing[mask].astype(bool)
        families = passing.groupby(keys).advanced.agg(["size", "any"])
        for cutoff in (1, 2):
            eligible = families[families["size"] >= cutoff]
            by_run = (~eligible["any"]).groupby(level=["partition", "seed_index"]).agg(["size","sum"])
            for (partition, seed), row in by_run.iterrows():
                rows.append(dict(policy=label, min_passing_members=cutoff, partition=partition,
                                 seed_index=seed, eligible_families=row["size"],
                                 families_with_no_true_pass_advanced=row["sum"]))
    pd.DataFrame(rows).to_csv(OUTPUT / "development_family_retention.csv",index=False)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    draws = np.load(RESULTS / "formal_draws.npy")
    with np.load(RESULTS / "formal_partitions.npz") as data:
        labels = data["y"].astype(bool)
        families, group = np.unique(data["scaffold"], return_inverse=True)
    n, g = len(labels), len(families)
    assert draws.shape == (5, 3, n, 8) and n == 1628
    weights = np.random.default_rng(20261126).multinomial(g, np.full(g, 1/g), size=1000)
    baseline, _, _, base_resamples = score_nearest(draws, labels, group, weights, 1, REFERENCE_QUOTA)
    budget = n + CHECK_TO_CALL_COST * REFERENCE_QUOTA
    existing = pd.read_csv(RESULTS / "replay" / "policy_runs.csv")
    rows = []
    for calls in (1, 2, 4, 8):
        affordable_quota = (budget - calls * n) // CHECK_TO_CALL_COST
        for design, quota in (("fixed_checks", REFERENCE_QUOTA), ("fixed_budget", affordable_quota)):
            error, fn, fp, resamples = score_nearest(draws, labels, group, weights, calls, quota)
            lower, upper = np.quantile(resamples - base_resamples, [.025, .975])
            rows.append(dict(design=design, calls_per_item=calls, checks=quota,
                             cost_in_one_call_units=calls*n + CHECK_TO_CALL_COST*quota,
                             mean_false_rejects=fn, mean_false_accepts=fp, balanced_error_pct=error,
                             delta_vs_one_call_pp=error-baseline, conditional_lo_pp=lower,
                             conditional_hi_pp=upper))
            if design == "fixed_checks":
                control = existing[(existing.policy == f"near{calls}") & (existing.quota_pct == 10)]
                if not control.empty:
                    assert np.isclose(error, 100*control.loss.mean(), rtol=0, atol=1e-7)
    pd.DataFrame(rows).to_csv(OUTPUT / "budget_scenarios.csv",index=False)
    rules = ["basic1", "full1", "near1", "weighted1", "random1"]
    ten = existing[(existing.quota_pct == 10) & existing.policy.isin(rules)]
    fixed = ten.groupby("policy")[["fn","fp"]].mean()
    fixed["loss_at_false_accept_cost_3"] = fixed.fn + 3 * fixed.fp
    fixed["advanced_items"] = labels.sum() - fixed.fn + fixed.fp
    fixed["fail_pct_among_advanced_pooled"] = 100 * fixed.fp / fixed.advanced_items
    fixed.to_csv(OUTPUT / "fixed_list_costs.csv")
    family_retention()


if __name__ == "__main__":
    main()
