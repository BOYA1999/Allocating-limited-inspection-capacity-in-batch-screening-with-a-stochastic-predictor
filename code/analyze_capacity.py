"""Compare fixed and staged rules at the number of inspections actually used.

Each staged replay uses the original 20% ceiling. Fixed rankings select the
same number of items. Intervals hold scores and chosen lists fixed.
"""
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

replay = import_module("replay_policies")
RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "validation"
POLICIES = ("adaptive_full", "one_call_basic", "one_call_nearest", "one_call_full")


def run():
    OUT.mkdir(exist_ok=True)
    with np.load(RESULTS / "formal_partitions.npz") as data:
        folds = data["folds"]
        passed = data["y"].astype(bool)
        family = data["scaffold"]
    dev_row = np.load(RESULTS / "pilot_dev_index.npy")
    inputs = np.load(RESULTS / "pilot_X.npy", mmap_mode="r")[dev_row]
    scores = np.load(RESULTS / "formal_draws.npy", mmap_mode="r")
    similarity = replay.nearest_training_similarity(inputs, folds)
    old = pd.read_csv(RESULTS / "replay" / "policy_runs.csv")
    old = old.query("quota_pct == 20 and policy == 'adaptive_full'").set_index(["partition", "seed"])
    ref_pass, ref_fail = int(passed.sum()), int((~passed).sum())
    quota = round(0.2 * len(passed))
    rows, all_decisions, all_lists = [], [], []

    for partition, fold in enumerate(folds):
        for seed, draws in enumerate(scores[partition]):
            means = {k: draws[:, :k].mean(1) for k in (1, 2, 4)}
            spreads = {k: draws[:, :k].std(1, ddof=1) if k > 1 else np.zeros(len(passed))
                       for k in (1, 2, 4)}
            full = {k: replay.observer(means[k], spreads[k], similarity[partition], fold,
                                       passed, k, "full")[0] for k in (1, 2, 4)}
            basic, _ = replay.observer(means[1], spreads[1], similarity[partition], fold,
                                       passed, 1, "basic")
            adaptive, used, calls, _ = replay.adaptive_plan(means, full, quota)
            q_used = int(used.sum())
            decisions, lists = [adaptive], [used]
            for risk in (basic, -np.abs(means[1] - 0.5), full[1]):
                selected = np.zeros(len(passed), dtype=bool)
                selected[np.argsort(-risk, kind="stable")[:q_used]] = True
                decisions.append(means[1] >= 0.5)
                lists.append(selected)
            for name, decision, checked in zip(POLICIES, decisions, lists):
                fn = int(np.sum(passed & ~decision & ~checked))
                fp = int(np.sum(~passed & decision & ~checked))
                loss = 50 * (fn / ref_pass + fp / ref_fail)
                calls_per_item = calls.mean() if name == "adaptive_full" else 1.0
                rows.append(dict(partition=partition, seed=seed, policy=name, available=quota,
                                 checked=checked.sum(), calls_per_item=calls_per_item,
                                 false_rejects=fn, false_accepts=fp, balanced_error_pct=loss))
                if name == "adaptive_full":
                    ref = old.loc[partition, seed]
                    assert (q_used, fn, fp) == (ref.checked, ref.fn, ref.fp)
                    assert np.isclose(calls_per_item, ref.calls) and np.isclose(loss, 100 * ref.loss)
            all_decisions.append(decisions)
            all_lists.append(lists)

    runs = pd.DataFrame(rows)
    summary = runs.groupby("policy", sort=False)[["checked", "calls_per_item", "false_rejects",
                                                   "false_accepts", "balanced_error_pct"]].mean()
    decisions = np.asarray(all_decisions)
    lists = np.asarray(all_lists)
    # Keep all runs for a sampled family together. Resample the class denominators, too.
    fn = (passed & ~decisions & ~lists).mean(axis=0)
    fp = (~passed & decisions & ~lists).mean(axis=0)
    families, group_id = np.unique(family, return_inverse=True)
    grouped_fn = np.column_stack([np.bincount(group_id, weights=v) for v in fn])
    grouped_fp = np.column_stack([np.bincount(group_id, weights=v) for v in fp])
    nplus = np.bincount(group_id, weights=passed)
    nminus = np.bincount(group_id, weights=~passed)
    rng = np.random.default_rng(replay.SEED)
    nfamilies = len(families)
    weights = np.stack([np.bincount(rng.integers(nfamilies, size=nfamilies), minlength=nfamilies)
                        for _ in range(1000)])
    boot = 50 * ((weights @ grouped_fn) / (weights @ nplus)[:, None] +
                 (weights @ grouped_fp) / (weights @ nminus)[:, None])
    contrasts = []
    for j, right in enumerate(POLICIES[1:], 1):
        lo, hi = np.quantile(boot[:, 0] - boot[:, j], [0.025, 0.975])
        point = summary.loc[POLICIES[0], "balanced_error_pct"] - summary.loc[right, "balanced_error_pct"]
        contrasts.append(dict(left=POLICIES[0], right=right, delta_pp=point, lo_pp=lo, hi_pp=hi))
    runs.to_csv(OUT / "capacity_runs.csv", index=False)
    summary.to_csv(OUT / "capacity_summary.csv")
    pd.DataFrame(contrasts).to_csv(OUT / "capacity_contrasts.csv", index=False)
    pairs = runs.loc[runs.policy == POLICIES[0], ["partition", "seed"]].to_numpy()
    np.savez_compressed(OUT / "capacity_items.npz", dev_row=dev_row, policy=POLICIES, run_ids=pairs,
                        model_decision=decisions, inspected=lists)
    print(summary.to_string())
    print(pd.DataFrame(contrasts).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
