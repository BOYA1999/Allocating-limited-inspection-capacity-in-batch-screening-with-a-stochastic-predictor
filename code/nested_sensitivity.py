"""One-run post hoc nested cross-fitting sensitivity using development data only.

Run from any directory with the project's Python environment. Excluding two
folds leaves the same three-fold training set for both outer/inner roles.
Fit each of those ten models once, then score the two omitted folds separately.
"""
import hashlib
import importlib
import itertools
import json
import os
from pathlib import Path
from unittest.mock import patch

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "2"

import torch  # Its Windows runtime DLLs must load before the RDKit DLLs.
import numpy as np
import pandas as pd
import rdkit
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
# Import the historical network, optimiser and descriptor functions without
# allowing that training script's import-time four-thread setting to override ours.
with patch.object(torch, "set_num_threads"):
    training = importlib.import_module("train_models")
replay = importlib.import_module("replay_policies")

SOURCE = Path(__file__).resolve().parents[1] / "results"
OUT = SOURCE / "validation"
SEED = 20261126
Q = 163


def input_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def similarity_matrix(fp):
    bits = np.asarray(fp, dtype=np.float32)
    intersect = bits @ bits.T
    counts = bits.sum(axis=1)
    union = counts[:, None] + counts[None, :] - intersect
    return np.divide(intersect, union, out=np.zeros_like(intersect), where=union > 0)


def features(probability, nearest_similarity):
    # Reproduce the historical one-call basic ranker, including its constant column.
    return np.column_stack((np.abs(probability - 0.5), nearest_similarity,
                            np.ones(len(probability), dtype=int)))


def inspect_top(scores, fold, quotas):
    selected = np.zeros(len(scores), dtype=bool)
    for k, quota in enumerate(quotas):
        rows = np.flatnonzero(fold == k)
        order = np.argsort(-scores[rows], kind="stable")
        selected[rows[order[:quota]]] = True
    assert selected.sum() == Q
    return selected


def evaluate(name, allocation_fold, quotas, scores, decisions, y, groups, items):
    denom = np.bincount(allocation_fold)
    probabilities = (np.array(quotas) / denom)[allocation_fold]
    masks = {"direct": np.zeros(len(y)), "uniform": probabilities}
    masks.update({key: inspect_top(val, allocation_fold, quotas)
                  for key, val in scores.items()})
    pos = y == 1
    fail = ~pos
    fn = pos & ~decisions
    fp = fail & decisions
    _, g = np.unique(groups, return_inverse=True)
    n_groups = int(g.max() + 1)
    count_pos = np.bincount(g, weights=pos)
    count_fail = np.bincount(g, weights=fail)
    # Intervals condition on this fit, the routing lists and the per-row
    # uniform probabilities. All policies use the same scaffold resamples.
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=1000)
    boot_pos, boot_fail = weights @ count_pos, weights @ count_fail
    valid = (boot_pos > 0) & (boot_fail > 0)
    policies, boot = {}, {}
    for key, mask in masks.items():
        items[name + "_" + key] = mask
        resid_fn = fn * (1.0 - mask)
        resid_fp = fp * (1.0 - mask)
        policies[key] = {"checks": float(np.sum(mask)), "false_rejects": float(resid_fn.sum()),
                         "false_accepts": float(resid_fp.sum()),
                         "balanced_error_pct": float(50 * (resid_fn.sum() / pos.sum() +
                                                            resid_fp.sum() / fail.sum()))}
        boot[key] = 50 * ((weights[valid] @ np.bincount(g, weights=resid_fn)) / boot_pos[valid] +
                          (weights[valid] @ np.bincount(g, weights=resid_fp)) / boot_fail[valid])
    differences = {}
    for left, right in (("basic_original", "uniform"), ("basic_nested", "uniform"),
                        ("nearest", "uniform"), ("basic_nested", "nearest"),
                        ("basic_original", "nearest"), ("basic_nested", "basic_original")):
        ci = np.quantile(boot[left] - boot[right], [0.025, 0.975])
        differences[left + "_minus_" + right] = {
            "difference_pp": policies[left]["balanced_error_pct"] - policies[right]["balanced_error_pct"],
            "conditional_95_ci_pp": ci.tolist()}
    return {"quotas": list(map(int, quotas)), "policies": policies, "differences": differences,
            "conditional_bootstrap_replicates": int(valid.sum())}


def validate_logged_draws(log, partition, seed_index, fold, outcomes, draws):
    """Check this prediction array against the training record for its actual fit."""
    if "runs" in log:
        seed = training.SEEDS[seed_index]
        matches = [r for r in log["runs"] if (r["partition"], r["seed"]) == (partition, seed)]
    else:
        matches = [r for r in log["per_run"] if (r["p"], r["s"]) == (partition, seed_index)]
    if len(matches) != 1:
        raise ValueError(f"Expected one training run for partition {partition}, seed index {seed_index}")
    row = matches[0]
    if "fold_auc" in row:
        means = draws.mean(axis=1)
        observed = [round(float(roc_auc_score(outcomes[fold == k], means[fold == k])), 3)
                    for k in np.unique(fold)]
        if observed != row["fold_auc"]:
            raise ValueError(f"Fold AUCs differ for partition {partition}, seed index {seed_index}")
    if "auc_1draw" in row:
        observed = round(float(roc_auc_score(outcomes, draws[:, 0])), 4)
        if observed != row["auc_1draw"]:
            raise ValueError(f"First-draw AUC differs for partition {partition}, seed index {seed_index}")
    if "fold_auc" not in row and "auc_1draw" not in row:
        raise ValueError("The training record contains no comparable AUC")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source_rows = np.load(SOURCE / "pilot_dev_index.npy")
    # Only select the development rows of source files. No held-out outcome is used.
    columns = ["Drug_ID", "Drug", "Y", "scaffold", "split", "fold"]
    dev = pd.read_csv(SOURCE / "split_pampa.csv", keep_default_na=False, usecols=columns)
    assert np.array_equal(np.flatnonzero(dev["split"].eq("dev")), source_rows)
    dev = dev.iloc[source_rows].reset_index(drop=True)
    archive = np.load(SOURCE / "formal_partitions.npz", allow_pickle=False)
    fold, y = archive["folds"][0], archive["y"].astype(np.int32)
    groups = dev["scaffold"].astype(str).to_numpy()
    assert np.array_equal(y, dev.Y) and np.array_equal(fold, dev.fold)
    assert np.array_equal(groups, archive["scaffold"])
    assert dev.groupby("scaffold").fold.nunique().max() == 1
    fp = np.load(SOURCE / "pilot_X.npy", mmap_mode="r")[source_rows]
    maccs = np.stack([training.maccs(s) for s in dev.Drug])
    descriptors = np.asarray([training.desc(s) for s in dev.Drug], dtype=np.float32)
    sim = similarity_matrix(fp)
    draws = np.load(SOURCE / "formal_draws.npy", mmap_mode="r")[0, 0]
    frozen = draws[:, 0]
    assert np.isfinite(frozen).all() and np.isfinite(descriptors).all()
    summary_archive = json.loads((SOURCE / "formal_train_log.json").read_text(encoding="utf-8"))
    validate_logged_draws(summary_archive, 0, 0, fold, y, draws)

    labels = np.unique(fold)
    assert np.array_equal(labels, np.arange(5)) and len(y) == 1628
    outer_similarity = np.empty(len(y), dtype=np.float32)
    for k in labels:
        held = fold == k
        outer_similarity[held] = sim[np.ix_(held, ~held)].max(axis=1)
    assert np.allclose(outer_similarity, np.load(SOURCE / "pilot_simmax.npy"), rtol=0, atol=1e-7)
    original_risk, _ = replay.observer(frozen, np.zeros(len(y)), outer_similarity, fold, y, 1, "basic")

    # Each row k holds inner OOF states generated strictly inside outer training set k.
    inner_score = np.full((5, len(y)), np.nan, dtype=np.float32)
    inner_sim = np.full_like(inner_score, np.nan)
    pair_log = []
    pair_keys = np.full((5, len(y)), -1, dtype=int)
    for a, b in itertools.combinations(range(5), 2):
        train = (fold != a) & (fold != b)
        train_seed = SEED + 100 * (a + 1) + b + 1
        mu = descriptors[train].mean(axis=0)
        sd = descriptors[train].std(axis=0) + 1e-6
        def make_x(selected):
            return np.hstack([fp[selected], maccs[selected],
                              (descriptors[selected] - mu) / sd]).astype(np.float32)
        net, loss = training.train_mlp(make_x(train), y[train].astype(np.float32), train_seed)
        net.train()
        key = 10 * a + b
        score_seeds = {}
        for outer, inner in ((a, b), (b, a)):
            target = fold == inner
            assert set(groups[train]).isdisjoint(groups[fold == outer])
            assert set(groups[train]).isdisjoint(groups[target])
            draw_seed = SEED + 10000 + 100 * (a + 1) + 10 * (b + 1) + inner
            torch.manual_seed(draw_seed)
            with torch.no_grad():
                inner_score[outer, target] = torch.sigmoid(net(torch.from_numpy(make_x(target)))).numpy()
            inner_sim[outer, target] = sim[np.ix_(target, train)].max(axis=1)
            pair_keys[outer, target] = key
            score_seeds[str(inner)] = draw_seed
        pair_log.append({"pair_key": key, "excluded_folds": [a,b], "train_items": int(train.sum()),
                         "train_families": int(np.unique(groups[train]).size), "train_seed": train_seed,
                         "draw_seed_by_inner_fold": score_seeds, "last_epoch_train_loss": float(loss)})
        print(f"Pair {a},{b} complete ({len(pair_log)}/10)", flush=True)

    nested_risk = np.full(len(y), np.nan)
    inner_tables, rankers = [], []
    for k in labels:
        valid = fold != k
        assert np.array_equal(np.isfinite(inner_score[k]), valid)
        assert np.array_equal(np.isfinite(inner_sim[k]), valid)
        idx = np.flatnonzero(valid)
        assert len(np.unique(idx)) == len(idx) and set(groups[idx]).isdisjoint(groups[~valid])
        inner_error = (inner_score[k, idx] >= 0.5) != y[idx]
        classifier = LogisticRegression(C=1.0, max_iter=3000)
        classifier.fit(features(inner_score[k, idx], inner_sim[k, idx]), inner_error)
        nested_risk[~valid] = classifier.predict_proba(features(frozen[~valid], outer_similarity[~valid]))[:,1]
        rankers.append({"outer_fold": int(k), "fit_items": int(valid.sum()), "fit_errors": int(inner_error.sum()),
                        "coef": classifier.coef_[0].tolist(), "intercept": float(classifier.intercept_[0])})
        inner_tables.append(pd.DataFrame({"outer_fold": k, "inner_fold": fold[idx], "dev_index": idx,
                             "source_row": source_rows[idx], "pair_key": pair_keys[k,idx], "reference": y[idx],
                             "one_call_score": inner_score[k,idx], "similarity_to_training": inner_sim[k,idx],
                             "error": inner_error.astype(int)}))
    assert np.isfinite(nested_risk).all()
    item_scores = {"nearest": -np.abs(frozen - 0.5), "basic_original": original_risk, "basic_nested": nested_risk}
    items = pd.DataFrame({"dev_index": np.arange(len(y)), "source_row": source_rows, "item_id": dev.Drug_ID,
                          "family": groups, "outer_fold": fold, "reference": y, "one_call_score": frozen,
                          "initial_pass": frozen >= 0.5, "outer_train_similarity": outer_similarity,
                          "original_basic_risk": original_risk, "nested_basic_risk": nested_risk})
    ideal = Q * np.bincount(fold) / len(y)
    quotas = np.floor(ideal).astype(int)
    leftovers = Q - quotas.sum()
    quotas[np.argsort(-(ideal - quotas), kind="stable")[:leftovers]] += 1
    allocation = {"fold_local": evaluate("fold_local", fold, quotas, item_scores, frozen >= 0.5, y, groups, items),
                  "pooled": evaluate("pooled", np.zeros(len(y), dtype=int), [Q], item_scores,
                                     frozen >= 0.5, y, groups, items)}
    historical = pd.read_csv(SOURCE / "replay/policy_runs.csv")
    historical = historical[(historical.partition == 0) & (historical.seed == 0)]
    for key, archived, pct in (("direct","direct1",0), ("uniform","random1",10),
                               ("nearest","near1",10), ("basic_original","basic1",10)):
        r = historical[(historical.policy == archived) & (historical.quota_pct == pct)].iloc[0]
        got = allocation["pooled"]["policies"][key]
        assert np.allclose([got["balanced_error_pct"], got["checks"], got["false_rejects"], got["false_accepts"]],
                           [100*r.loss, r.checked, r.fn, r.fp], rtol=0, atol=1e-6), key
    inputs = ["formal_draws.npy", "formal_partitions.npz", "pilot_X.npy", "pilot_dev_index.npy",
              "split_pampa.csv", "formal_train_log.json", "replay/policy_runs.csv"]
    summary = {
        "design": "Post hoc, first partition and first model seed only, five family-grouped outer folds. No held-out batch evaluation.",
        "partition": 0, "model_seed": SEED, "model_calls_per_item": 1, "quota": Q,
        "outer_scores": "Unchanged single-draw, outer-fold predictions from train_models.py, drawn from first archive model seed.",
        "archive_checks": "First-draw AUC and folds/targets checked; historical pooled direct, uniform, nearest and basic counts and errors reproduced.",
        "inner_design": "Four remaining folds used for inner OOF scores. Ten distinct three-fold neural networks. For each scoring row both the inner and outer folds were absent from model fitting, standardisation and the similarity reference.",
        "quota_design": "Primary fold_local keeps selection independent across outer folds. Largest-remainder apportionment of 163 slots by fold size, stable ties in ascending fold order. Uniform selection probabilities = fold quota/fold size. Secondary pooled allocates top 163 across five scores for direct comparison to the archived replay; other folds influence the batch cutoff.",
        "uncertainty": "Post hoc conditional percentile intervals. Resample development families jointly with replacement while holding all predictions, selections and uniform inclusion probabilities fixed. No training-seed or partition uncertainty in these intervals.",
        "fold_sizes": np.bincount(fold).tolist(), "pair_fits": pair_log, "outer_rankers": rankers,
        "versions": {"numpy": np.__version__, "torch": str(torch.__version__), "sklearn": sklearn.__version__,
                     "rdkit": rdkit.__version__}, "torch_cpu_threads": torch.get_num_threads(),
        "inputs_sha256": {f: input_hash(SOURCE / f) for f in inputs}, "allocation": allocation}
    items.to_csv(OUT / "nested_item_scores.csv", index=False, float_format="%.17g")
    pd.concat(inner_tables, ignore_index=True).to_csv(OUT / "nested_inner_oof.csv", index=False, float_format="%.17g")
    (OUT / "nested_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name, metrics in allocation.items():
        print(name, {k: round(v["balanced_error_pct"], 4) for k,v in metrics["policies"].items()}, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
