"""Matched endpoint sensitivity on the first archived partition and three model seeds.

Run with the project Python. Fit one seed with --seed, summarize completed runs
with --summarize-only, or run all fits and the summary without arguments.
"""
import argparse
from importlib import import_module

endpoint = import_module("endpoint_sensitivity")
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SEEDS = endpoint.original.SEEDS
OUT = endpoint.RESULTS / "sensitivity" / "endpoint_seeds"
ARCHIVED = endpoint.RESULTS / "validation"
ENDPOINTS = ("strict_gt100", "distributed")


def fit(seed):
    endpoint.OUT = OUT / str(seed)
    endpoint.SEED = seed
    endpoint.main()
    with threadpool_limits(limits=2):
        endpoint.nested_routing()


def load_seed(folder):
    read = lambda name: pd.read_csv(folder / name, keep_default_na=False,
                                    float_precision="round_trip", dtype={"cid": str})
    items = read("endpoint_items.csv")
    nested = read("endpoint_nested_items.csv")
    keys = ["row_id", "cid", "fold", "family"]
    if not items[keys].equals(nested[keys]) or not items.row_id.is_unique:
        raise ValueError(f"Mismatched item identities in {folder}")
    return items, nested


def differences(false_reject, false_accept, families, labels, draws):
    family_count = int(families.max()) + 1
    totals = lambda x: np.bincount(families, weights=x, minlength=family_count)
    p, n = float(labels.sum()), float((~labels).sum())
    delta = 50 * (false_reject.sum() / p + false_accept.sum() / n)
    resampled = 50 * ((draws @ totals(false_reject)) / (draws @ totals(labels))
                      + (draws @ totals(false_accept)) / (draws @ totals(~labels)))
    return delta, *np.quantile(resampled, [0.025, 0.975])


def summarize():
    baselines, archived_nested = load_seed(ARCHIVED)
    family_names, family_index = np.unique(baselines.family, return_inverse=True)
    n_families = len(family_names)
    # Keep the first-seed resamples identical to the original audit, including draw order.
    resampled_families = np.random.default_rng(20261126).integers(n_families, size=(1000, n_families))
    weights = np.stack([np.bincount(sample, minlength=n_families) for sample in resampled_families])
    records = []
    policy_tables = []
    paired_items = {name: [] for name in ENDPOINTS}
    for seed in SEEDS:
        folder = OUT / str(seed)
        items, nested = load_seed(folder)
        keys = ["row_id", "cid", "fold", "family", *ENDPOINTS]
        if not items[keys].equals(baselines[keys]):
            raise ValueError("Endpoint sensitivity changed its eligible rows or partition")
        base_policies = pd.read_csv(folder / "endpoint_policies.csv")
        nested_policies = pd.read_csv(folder / "endpoint_nested_policies.csv")
        columns = ["endpoint", "policy", "balanced_error_pct", "false_rejects", "false_accepts"]
        policies = pd.concat([base_policies[columns], nested_policies[columns]], ignore_index=True)
        policies.insert(0, "seed", seed)
        policy_tables.append(policies)
        for name in ENDPOINTS:
            labels = items[name].to_numpy(dtype=bool)
            direct = items[f"{name}_direct_pass"].to_numpy()
            nearest = items[f"{name}_nearest_check"].to_numpy()
            basic = nested[f"{name}_checked"].to_numpy()
            if basic.sum() != 163 or nearest.sum() != 163:
                raise ValueError("Each inspection list must contain 163 items")
            if seed == SEEDS[0]:
                for suffix in ("score", "direct_pass", "rank", "nearest_check"):
                    np.testing.assert_array_equal(items[f"{name}_{suffix}"], baselines[f"{name}_{suffix}"])
                np.testing.assert_array_equal(nested[f"{name}_rank"], archived_nested[f"{name}_rank"])
            # A checked item always takes its reference decision. Both lists share base decisions.
            missed = nearest.astype(int) - basic.astype(int)
            df_reject = (labels & ~direct) * missed
            df_accept = (~labels & direct) * missed
            overlap = int((nearest & basic).sum())
            delta, lower, upper = differences(df_reject, df_accept, family_index, labels, weights)
            indexed = policies[policies.endpoint == name].set_index("policy").balanced_error_pct
            np.testing.assert_allclose(delta, indexed["nested_basic"] - indexed["nearest"], atol=1e-10)
            records.append([seed, name, delta, lower, upper, overlap])
            paired_items[name].append((df_reject, df_accept, overlap))

    for name, pairs in paired_items.items():
        labels = baselines[name].to_numpy(dtype=bool)
        reject, accept, overlap = zip(*pairs)
        delta, lower, upper = differences(np.mean(reject, axis=0), np.mean(accept, axis=0),
                                          family_index, labels, weights)
        records.append(["mean", name, delta, lower, upper, np.mean(overlap)])
    contrasts = pd.DataFrame(records, columns=["seed", "endpoint", "basic_minus_nearest_pp",
                            "conditional_lower_pp", "conditional_upper_pp", "shared_of_163"])
    policy_rows = pd.concat(policy_tables, ignore_index=True)
    means = (policy_rows.drop(columns="seed").groupby(["endpoint", "policy"], as_index=False)
             .mean(numeric_only=True).assign(seed="mean"))
    pd.concat([policy_rows, means], ignore_index=True).to_csv(OUT / "policy_summary.csv", index=False)
    contrasts.to_csv(OUT / "paired_contrasts.csv", index=False)
    print(contrasts.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--seed", type=int, choices=SEEDS)
    choice.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.seed is not None:
        fit(args.seed)
    else:
        if not args.summarize_only:
            for seed in SEEDS:
                fit(seed)
        summarize()
