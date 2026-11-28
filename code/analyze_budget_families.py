"""Compare costs and family retention for the frozen development replay.

Run compare_designs.py first. Inspection-to-call ratios are hypothetical.
"""
import importlib

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

audit = importlib.import_module("compare_designs")
OUT = audit.OUTPUT
RATIOS = (25, 50, 100, 250, 1000)
CALLS = (1, 2, 4, 8)
QUOTA = audit.REFERENCE_QUOTA
POLICIES = ("direct", "uniform", "nearest", "basic_nested")


def budget_grid(labels, groups):
    draws = np.load(audit.RESULTS / "formal_draws.npy")
    n = len(labels)
    assert draws.shape == (5, 3, n, 8)
    g = max(groups) + 1
    weights = np.random.default_rng(20261126).multinomial(g, np.full(g, 1/g), size=1000)
    scores = {}

    def score(calls, checks):
        key = (calls, checks)
        if key not in scores:
            scores[key] = audit.score_nearest(draws, labels, groups, weights, calls, checks)
        return scores[key]

    reference_error, _, _, reference_boot = score(1, QUOTA)
    rows = []
    for ratio in RATIOS:
        cap = n + ratio * QUOTA
        for calls in CALLS:
            available = (cap - n * calls) // ratio
            for design, checks in (("fixed_checks", QUOTA), ("fixed_budget", available)):
                feasible = checks >= 0
                row = dict(ratio=ratio, design=design, calls_per_item=calls,
                           feasible=feasible, reference_budget=cap)
                if feasible:
                    cost = calls * n + ratio * checks
                    if design == "fixed_budget":
                        assert cost <= cap < cost + ratio
                    error, fn, fp, boot = score(calls, checks)
                    lo, hi = np.quantile(boot - reference_boot, [0.025, 0.975])
                    row.update(checks=checks, cost_in_one_call_units=cost,
                               mean_false_rejects=fn, mean_false_accepts=fp,
                               balanced_error_pct=error, delta_vs_one_call_pp=error-reference_error,
                               conditional_lo_pp=lo, conditional_hi_pp=hi)
                rows.append(row)
    grid = pd.DataFrame(rows)
    original = pd.read_csv(OUT / "budget_scenarios.csv").set_index(["calls_per_item", "design"]).sort_index()
    repeated = grid[grid.ratio.eq(100)].set_index(["calls_per_item", "design"]).sort_index()
    np.testing.assert_allclose(repeated[original.columns], original, rtol=1e-9, atol=1e-9)
    grid.to_csv(OUT / "cost_ratio_grid.csv", index=False)
    return grid


def family_outcomes(labels, groups):
    data = pd.read_csv(audit.RESULTS / "validation" / "nested_all_item_scores.csv.gz")
    assert len(data) == 15 * len(labels)
    assert not data.duplicated(["partition", "seed_index", "dev_index"]).any()
    np.testing.assert_array_equal(data.reference, labels[data.dev_index])
    data["family"] = groups[data.dev_index]
    n = len(labels)
    counts = np.bincount(groups[labels], minlength=max(groups)+1)
    # For k passing members all initially rejected, a uniform sample of Q misses
    # all k with probability choose(N-k,Q)/choose(N,Q).
    no_uniform = np.r_[1.0, np.cumprod(1 - QUOTA / (n - np.arange(counts.max())))]
    run_rows, contrast_rows = [], []
    family_risks = {rule: [] for rule in POLICIES}
    for (partition, seed), run in data.groupby(["partition", "seed_index"]):
        assert len(run) == n and run.pooled_nearest.sum() == run.pooled_basic_nested.sum() == QUOTA
        positive = run[run.reference.eq(1)]
        initial = positive.initial_pass.to_numpy()
        families = positive.family.to_numpy()
        missed = {}
        for rule in ("direct", "nearest", "basic_nested"):
            selected = positive["pooled_" + rule].to_numpy(dtype=bool)
            advanced = np.bincount(families[initial | selected], minlength=len(counts))
            missed[rule] = advanced == 0
        missed["uniform"] = missed["direct"] * no_uniform[counts]
        for rule in POLICIES:
            family_risks[rule].append(missed[rule])
            for cutoff in (1, 2):
                eligible = counts >= cutoff
                loss = missed[rule][eligible].sum()
                run_rows.append(dict(policy=rule, min_passing_members=cutoff, partition=partition,
                                     seed_index=seed, eligible_families=eligible.sum(),
                                     families_with_no_true_pass_advanced=loss,
                                     families_retained=eligible.sum()-loss))
    runs = pd.DataFrame(run_rows)
    index = ["policy", "min_passing_members", "partition", "seed_index"]
    metric = "families_with_no_true_pass_advanced"
    old = pd.read_csv(OUT / "development_family_retention.csv").set_index(index)
    verified = runs[~runs.policy.eq("uniform")].set_index(index)[metric]
    np.testing.assert_array_equal(verified, old.loc[verified.index, metric])
    assert sum(counts == 1) == 824 and sum(counts >= 2) == 157
    for cutoff in (1, 2):
        eligible = counts >= cutoff
        g = eligible.sum()
        weights = np.random.default_rng(20261128).multinomial(g, np.full(g, 1/g), size=1000)
        risks = {rule: np.mean(family_risks[rule], axis=0)[eligible] for rule in POLICIES}
        for rule, base in (("nearest", "uniform"), ("basic_nested", "uniform"), ("basic_nested", "nearest")):
            paired = 100 * (risks[rule] - risks[base])
            lo, hi = np.quantile(weights @ paired / g, [0.025, 0.975])
            contrast_rows.append(dict(policy=rule, comparator=base, min_passing_members=cutoff,
                                      eligible_families=g, delta_missed_pct_pp=paired.mean(),
                                      conditional_lo_pp=lo, conditional_hi_pp=hi))
    runs.to_csv(OUT / "family_runs.csv", index=False)
    pd.DataFrame(contrast_rows).to_csv(OUT / "family_contrasts.csv", index=False)
    return runs








def main():
    with np.load(audit.RESULTS / "formal_partitions.npz") as part:
        labels = part["y"].astype(bool)
        groups = np.unique(part["scaffold"], return_inverse=True)[1]
    assert len(labels) == 1628
    with threadpool_limits(limits=1):
        budget_grid(labels, groups)
        family_outcomes(labels, groups)
    print(f"Wrote budget and family tables to {OUT}")


if __name__ == "__main__":
    main()
