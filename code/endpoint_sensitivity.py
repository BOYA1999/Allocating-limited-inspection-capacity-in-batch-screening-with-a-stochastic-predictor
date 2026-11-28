"""Retrain the original one-call screen at two endpoints on matched P0 development rows."""

import argparse
import csv
import json
import os
from collections import defaultdict
from decimal import Decimal
from importlib import import_module
from itertools import combinations
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "2"

import torch
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

original = import_module("train_models")
torch.set_num_threads(2)
torch.set_num_interop_threads(1)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "validation"
SEED = original.SEEDS[0]


def strict_label(value):
    """A lower bound is sufficient only when every allowed value is above 100."""
    if value == "N/F":
        return None
    if value.startswith(">"):
        return 1 if Decimal(value[1:]) >= 100 else None
    return int(Decimal(value) > 100)


def map_source(split):
    matches = defaultdict(list)
    with (ROOT / "data/raw/pubchem_AID1508612.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["PUBCHEM_CID"]:
                matches[row["PUBCHEM_CID"]].append(row)
    audit = []
    for row_id, row in split.iterrows():
        records = matches[row.Drug_ID]
        labels = {strict_label(r["Permeability"]) for r in records}
        if not records:
            status = "no_matched_cid"
        elif None in labels or len(labels) != 1:
            status = "unresolved_source_record"
        else:
            status = "included"
        audit.append(dict(row_id=row_id, cid=row.Drug_ID, split=row.split, fold=row.fold,
                          family=row.scaffold, distributed=int(row.Y), status=status,
                          strict_gt100=next(iter(labels)) if status == "included" else None,
                          source_sids="|".join(r["PUBCHEM_SID"] for r in records),
                          source_values="|".join(r["Permeability"] for r in records),
                          source_bands="|".join(r["Phenotype"] for r in records)))
    mapped = pd.DataFrame(audit)
    mapped["strict_gt100"] = mapped.strict_gt100.astype("Int64")
    return mapped


def descriptors(rows, split):
    ids = rows.row_id.to_numpy()
    structures = split.Drug.iloc[ids]
    fp = np.load(RESULTS / "pilot_X.npy", mmap_mode="r")[ids]
    keys = np.stack([original.maccs(s) for s in structures])
    desc = np.asarray([original.desc(s) for s in structures], dtype=np.float32)
    return fp, keys, desc


def standardized_features(features, train):
    fp, keys, desc = features
    mu, sd = desc[train].mean(0), desc[train].std(0) + 1e-6
    return np.hstack([fp, keys, (desc - mu) / sd]).astype(np.float32)


def first_call(model, x, seed):
    model.train()
    torch.manual_seed(seed)
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(x))).numpy()


def retrain(rows, split):
    features = descriptors(rows, split)
    folds = rows.fold.to_numpy()
    if rows.groupby("family").fold.nunique().max() != 1 or set(folds) != set(range(5)):
        raise ValueError("Each family must occur in exactly one of the five original folds")
    scores = {}
    for endpoint in ("strict_gt100", "distributed"):
        labels = rows[endpoint].to_numpy(dtype=np.float32)
        score = np.full(len(rows), np.nan, dtype=np.float32)
        for k in range(5):
            test = folds == k
            train = ~test
            x = standardized_features(features, train)
            model, _ = original.train_mlp(x[train], labels[train], SEED + k)
            score[test] = first_call(model, x[test], SEED + 1000 + 10 * k)
            print(f"{endpoint} fold {k}: scored {test.sum()} items", flush=True)
        if not np.isfinite(score).all():
            raise ValueError("Missing out-of-fold predictions")
        scores[endpoint] = score
    return scores


def evaluate(rows, scores):
    n = len(rows)
    q = round(0.10 * n)
    details = rows.copy()
    totals = []
    for endpoint, score in scores.items():
        label = rows[endpoint].to_numpy(dtype=bool)
        direct = score >= 0.5
        p, f = int(label.sum()), int((~label).sum())
        distance = np.abs(score - 0.5)
        order = np.argsort(distance, kind="stable")
        rank = np.empty(n, dtype=int)
        rank[order] = np.arange(1, n + 1)
        choices = {"direct": np.zeros(n), "uniform": np.full(n, q / n), "nearest": rank <= q}
        details[f"{endpoint}_score"] = score
        details[f"{endpoint}_direct_pass"] = direct
        details[f"{endpoint}_distance"] = distance
        details[f"{endpoint}_rank"] = rank
        details[f"{endpoint}_nearest_check"] = choices["nearest"]
        details[f"{endpoint}_nearest_final_pass"] = np.where(choices["nearest"], label, direct)
        details[f"{endpoint}_uniform_check_probability"] = q / n
        for policy, checks in choices.items():
            fn = np.sum((label & ~direct) * (1.0 - checks))
            fp = np.sum((~label & direct) * (1.0 - checks))
            loss = 50 * (fn / p + fp / f)
            if policy == "direct":
                direct_loss = loss
            totals.append(dict(endpoint=endpoint, policy=policy, n=n, pass_n=p, fail_n=f,
                               quota=0 if policy == "direct" else q, calls_per_item=1,
                               false_rejects=fn, false_accepts=fp, balanced_error_pct=loss,
                               gain_vs_direct_pp=direct_loss - loss, endpoint_auc=roc_auc_score(label, score)))
    return details, pd.DataFrame(totals)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(RESULTS / "split_pampa.csv", dtype={"Drug_ID": str}, keep_default_na=False)
    meta = pd.read_csv(RESULTS / "pilot_meta.csv", dtype={"Drug_ID": str}, keep_default_na=False)
    if not split[meta.columns].equals(meta):
        raise ValueError("Cached descriptor rows differ from the frozen split")
    mapping = map_source(split)
    original_dev = mapping[mapping.split == "dev"]
    with np.load(RESULTS / "formal_partitions.npz") as archive:
        if not np.array_equal(original_dev.fold.to_numpy(), archive["folds"][0]):
            raise ValueError("Split does not match the first archived partition")
    eligible = mapping.status == "included"
    rows = mapping[eligible & (mapping.split == "dev")].reset_index(drop=True)
    summaries = []
    for subset, group in mapping.groupby("split"):
        included = group[group.status == "included"]
        summaries.append(dict(split=subset, source_rows=len(group), identified=len(included),
                              excluded=len(group) - len(included), strict_pass=int(included.strict_gt100.sum()),
                              strict_fail=int((included.strict_gt100 == 0).sum()),
                              changed=int((included.strict_gt100 != included.distributed).sum())))
    mapping.to_csv(OUT / "endpoint_mapping.csv", index=False)
    print(summaries, flush=True)
    with threadpool_limits(limits=2):
        scores = retrain(rows, split)
        details, policies = evaluate(rows, scores)
    details.to_csv(OUT / "endpoint_items.csv", index=False)
    policies.to_csv(OUT / "endpoint_policies.csv", index=False)
    summary = dict(partition=0, seed=SEED, folds=5, per_endpoint_outer_fits=5, fit_scope="development only",
                   cutoff=100, units="10^-6 cm/s", source_assay=1508612,
                   eligibility="All matched SID records must imply the same strict binary class. "
                               "N/F, absent CID and unresolved bounds are excluded.",
                   endpoints="Both endpoints retrained separately on identical eligible records and folds. "
                             "The distributed control uses the original file labels.",
                   uncertainty="One partition and one seed. Descriptive comparison only.",
                   allocation="One stochastic score per item. Stable ascending absolute distance to 0.5. "
                              "Perfect verification. Uniform residual counts are analytic expectations.",
                   nested_observer="Separate nested outputs use ten leave-two-folds-out predictor fits and "
                                   "five logistic observer fits per endpoint. Observer training data exclude "
                                   "all outer evaluation families, including from inner predictor fitting and "
                                   "nearest-training similarity. Stable descending risk selects 163 items.",
                   counts=summaries,
                   folds_by_endpoint=rows.groupby("fold").agg(n=("fold", "size"),
                           strict_pass=("strict_gt100", "sum"), distributed_pass=("distributed", "sum"))
                           .reset_index().to_dict("records"))
    (OUT / "endpoint_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(policies.to_string(index=False), flush=True)


def nested_routing():
    """For each outer fold, obtain observer fitting scores only from the other four folds."""
    split = pd.read_csv(RESULTS / "split_pampa.csv", dtype={"Drug_ID": str}, keep_default_na=False)
    rows = pd.read_csv(OUT / "endpoint_items.csv", dtype={"cid": str}, keep_default_na=False)
    if not np.array_equal(rows.cid, split.Drug_ID.iloc[rows.row_id]):
        raise ValueError("Stored outer predictions do not match the source rows")
    features = descriptors(rows, split)
    fp = features[0].astype(np.float32)
    intersection = fp @ fp.T
    count = fp.sum(axis=1)
    union = count[:, None] + count[None, :] - intersection
    similarity = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    folds = rows.fold.to_numpy()
    policies = pd.read_csv(OUT / "endpoint_policies.csv")
    output = rows[["row_id", "cid", "fold", "family"]].copy()
    results = []
    endpoints = ("strict_gt100", "distributed")
    for endpoint in endpoints:
        y = rows[endpoint].to_numpy(dtype=bool)
        direct_score = rows[f"{endpoint}_score"].to_numpy(dtype=np.float32)
        inner_scores = np.full((5, len(y)), np.nan)
        inner_similarity = np.full_like(inner_scores, np.nan)
        for i, j in combinations(range(5), 2):
            train = (folds != i) & (folds != j)
            x = standardized_features(features, train)
            model, _ = original.train_mlp(x[train], y[train].astype(np.float32), SEED + 100 + 5*i+j)
            # Both outer-fold analyses can reuse this fit because the same two folds are absent.
            for outer, inner in ((i, j), (j, i)):
                test = folds == inner
                inner_scores[outer, test] = first_call(model, x[test], SEED + 4000 + 10*outer + inner)
                inner_similarity[outer, test] = similarity[np.ix_(test, train)].max(axis=1)
        risk = np.empty(len(y))
        for outer in range(5):
            test = folds == outer
            train = ~test
            training_scores = inner_scores[outer, train]
            if not np.isfinite(training_scores).all() or np.isfinite(inner_scores[outer, test]).any():
                raise ValueError("Incomplete or contaminated observer calibration set")
            calibration = np.column_stack([abs(training_scores - 0.5), inner_similarity[outer, train],
                                           np.ones(train.sum())])
            held = np.column_stack([abs(direct_score[test] - 0.5), similarity[np.ix_(test, train)].max(axis=1),
                                    np.ones(test.sum())])
            fit = LogisticRegression(C=1.0, max_iter=3000)
            fit.fit(calibration, (training_scores >= 0.5) != y[train])
            risk[test] = fit.predict_proba(held)[:, 1]
        rank = np.empty(len(y), dtype=int)
        rank[np.argsort(-risk, kind="stable")] = np.arange(1, len(y)+1)
        q = round(0.10 * len(y))
        checked = rank <= q
        decision = direct_score >= 0.5
        fn = int((y & ~decision & ~checked).sum())
        fp_count = int((~y & decision & ~checked).sum())
        loss = 50 * (fn/y.sum() + fp_count/(~y).sum())
        direct = policies[(policies.endpoint == endpoint) & (policies.policy == "direct")].iloc[0]
        output[f"{endpoint}_risk"] = risk
        output[f"{endpoint}_rank"] = rank
        output[f"{endpoint}_checked"] = checked
        results.append(dict(endpoint=endpoint, policy="nested_basic", n=len(y), quota=q, false_rejects=fn,
                            false_accepts=fp_count, balanced_error_pct=loss,
                            gain_vs_direct_pp=direct.balanced_error_pct - loss,
                            shared_with_nearest=int((checked & rows[f"{endpoint}_nearest_check"]).sum())))
        print(f"Nested observer completed for {endpoint}", flush=True)
    output.to_csv(OUT / "endpoint_nested_items.csv", index=False)
    table = pd.DataFrame(results)
    table.to_csv(OUT / "endpoint_nested_policies.csv", index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nested-only", action="store_true",
                        help="Reuse endpoint_items.csv and fit the nested basic observers only.")
    args = parser.parse_args()
    if not args.nested_only:
        main()
    with threadpool_limits(limits=2):
        nested_routing()
