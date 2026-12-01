"""Replay frozen screening scores with independent outer-fold queues.

Run with the project Python: python code/external_review_analysis.py
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
SEED = 20261126
POLICIES = ("direct", "uniform", "nearest", "nested", "class_cost", "oracle")
CONTRASTS = [
    ("direct", "uniform"), ("uniform", "nearest"), ("uniform", "nested"),
    ("direct", "nested"), ("nested", "nearest"), ("class_cost", "nested"),
    ("class_cost", "nearest"), ("uniform", "class_cost"), ("nested", "oracle"),
    ("uniform", "oracle"),
]


def quotas(fold):
    counts = np.bincount(fold)
    total = int(np.floor(len(fold) * 0.10 + 0.5))
    base, remainder = np.divmod(total * counts, len(fold))
    order = np.argsort(-remainder, kind="stable")
    base[order[:total - base.sum()]] += 1
    return base


def top_by_fold(priority, fold, allocation):
    checked = np.zeros(len(fold), dtype=bool)
    for k, q in enumerate(allocation):
        idx = np.flatnonzero(fold == k)
        order = np.argsort(-priority[idx], kind="stable")
        checked[idx[order[:q]]] = True
    return checked


def logit_score(raw):
    p = np.clip(raw.astype(float), 1e-6, 1 - 1e-6)
    return (np.log(p) - np.log1p(-p)).reshape(-1, 1)


def calibrate(fold, y, archived):
    prior = np.empty(len(y))
    calibrated = np.empty(len(y))
    parameters = []
    for k in range(5):
        train = fold != k
        inner = archived["inner_score"][k]
        assert np.array_equal(np.isfinite(inner), train)
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-8)
        model.fit(logit_score(inner[train]), y[train])
        prior[~train] = y[train].mean()
        calibrated[~train] = model.predict_proba(logit_score(archived["score"][~train]))[:, 1]
        parameters.append(dict(fold=k, train_n=int(train.sum()), train_pass=int(y[train].sum()),
                               intercept=model.intercept_[0], coefficient=model.coef_[0, 0]))
    return prior, calibrated, parameters


def percentile(values):
    return dict(zip(("lower_95", "upper_95"), np.quantile(values, [.025, .975])))


def evaluate(scenario, keep, dev, inputs, record_checks):
    y = dev.Y.to_numpy()[keep]
    scaffold, gid = np.unique(dev.scaffold.to_numpy()[keep], return_inverse=True)
    pass_n = int(y.sum())
    fail_n = len(y) - pass_n
    rng = np.random.default_rng(SEED)
    weights = np.stack([np.bincount(rng.integers(len(scaffold), size=len(scaffold)),
                                    minlength=len(scaffold)) for _ in range(1000)]).astype(float)
    def group_sum(v):
        return np.bincount(gid, weights=v, minlength=len(scaffold))
    boot_pass, boot_fail = weights @ group_sum(y), weights @ group_sum(1-y)
    assert min(boot_pass.min(), boot_fail.min()) > 0
    rows, profiles, overlaps = [], [], []
    families = defaultdict(list)
    checked_by_class = defaultdict(list)
    calibration = defaultdict(list)
    for p, s, archived, prior_all, calibrated_all, mean8_all in inputs:
        fold = archived["fold"][keep]
        raw, nested = archived["score"][keep], archived["nested"][keep]
        prior, calibrated, mean8 = prior_all[keep], calibrated_all[keep], mean8_all[keep]
        checked_per_fold = quotas(fold)
        sizes = np.bincount(fold)
        accepted = raw >= 0.5
        fn, fp = (y == 1) & ~accepted, (y == 0) & accepted
        cost_score = np.where(accepted, (1 - calibrated) / (1 - prior), calibrated / prior)
        ranks = dict(nearest=-np.abs(raw - 0.5), nested=nested, class_cost=cost_score,
                     oracle=fn / pass_n + fp / fail_n)
        masks = {name: top_by_fold(v, fold, checked_per_fold) for name, v in ranks.items()}
        masks.update(direct=np.zeros(len(y)), uniform=(checked_per_fold / sizes)[fold])
        shared = int(np.sum(masks["nearest"] & masks["nested"]))
        overlaps.append(dict(partition=p, seed_index=s, shared_checks=shared, checks=int(checked_per_fold.sum()),
                             pct_of_quota=100*shared/checked_per_fold.sum()))
        if scenario == "all_records":
            archived_rows = record_checks.get_group((p, s)).sort_values("dev_index")
            assert np.array_equal(archived_rows.source_row, archived["source_rows"])
            for ours, theirs in (("nearest", "nearest"), ("nested", "basic_nested"),
                                 ("uniform", "uniform"), ("direct", "direct")):
                np.testing.assert_allclose(masks[ours], archived_rows["fold_local_" + theirs], rtol=0, atol=2e-15)
        for k, size in enumerate(sizes):
            inside = fold == k
            sim = archived["similarity"][keep][inside]
            profiles.append(dict(partition=p, seed_index=s, fold=k, n=size, pass_n=y[inside].sum(),
                                 fail_n=size-y[inside].sum(), families=len(np.unique(gid[inside])),
                                 quota=checked_per_fold[k], uniform_inclusion=checked_per_fold[k]/size,
                                 median_max_training_similarity=np.median(sim),
                                 q25_max_training_similarity=np.quantile(sim, .25),
                                 q75_max_training_similarity=np.quantile(sim, .75)))
        for name, pred in dict(training_prior=prior, one_score=raw, eight_mean=mean8,
                               calibrated_one_score=calibrated).items():
            calibration[name].append(group_sum((pred.astype(float) - y) ** 2))
        for name in POLICIES:
            checked = masks[name]
            resid_fn, resid_fp = fn * (1.0 - checked), fp * (1.0 - checked)
            a, b = resid_fn.sum(), resid_fp.sum()
            rows.append(dict(partition=p, seed_index=s, model_seed=int(archived["model_seed"]), policy=name,
                             checks=checked.sum(), false_rejects=a, false_accepts=b,
                             corrected_false_rejects=fn.sum()-a, corrected_false_accepts=fp.sum()-b,
                             released=pass_n-a+b, balanced_error_pct=50*(a/pass_n+b/fail_n)))
            families[name].append(np.stack([group_sum(resid_fn), group_sum(resid_fp)]))
            checked_by_class[name].append(np.stack([group_sum(checked*y), group_sum(checked*(1-y))]))
    runs = pd.DataFrame(rows)
    summaries, differences, brier = [], [], []
    errors = {}
    for name in POLICIES:
        r = runs[runs.policy == name]
        mean = r.mean(numeric_only=True)
        fn, fp = np.mean(families[name], axis=0)
        boot_fn, boot_fp = weights @ fn, weights @ fp
        fn_bounds = np.quantile(100*boot_fn/boot_pass, [.025, .975])
        fp_bounds = np.quantile(100*boot_fp/boot_fail, [.025, .975])
        released_bounds = np.quantile(100*boot_fp/(boot_pass-boot_fn+boot_fp), [.025, .975])
        errors[name] = 50 * (boot_fn / boot_pass + boot_fp / boot_fail)
        corrected = mean.corrected_false_rejects + mean.corrected_false_accepts
        summaries.append(dict(policy=name, n=len(y), reference_pass=pass_n, reference_fail=fail_n,
                              checks=mean.checks, balanced_error_pct=mean.balanced_error_pct,
                              **percentile(errors[name]), false_rejects=mean.false_rejects,
                              false_accepts=mean.false_accepts,
                              false_reject_pct_of_pass=100*mean.false_rejects/pass_n,
                              false_reject_pct_lower_95=fn_bounds[0], false_reject_pct_upper_95=fn_bounds[1],
                              false_accept_pct_of_fail=100*mean.false_accepts/fail_n,
                              false_accept_pct_lower_95=fp_bounds[0], false_accept_pct_upper_95=fp_bounds[1],
                              false_accept_pct_of_released=100*mean.false_accepts/mean.released,
                              false_accept_pct_of_released_lower_95=released_bounds[0],
                              false_accept_pct_of_released_upper_95=released_bounds[1],
                              mean_released=mean.released, mean_errors_corrected=corrected,
                              pct_checked_corrected=100*corrected/mean.checks if mean.checks else np.nan))
    pivot = runs.pivot(index=["partition", "seed_index"], columns="policy", values="balanced_error_pct")
    assert (pivot.oracle <= pivot.min(axis=1)+1e-12).all()
    for a, b in CONTRASTS:
        delta = pivot[a] - pivot[b]
        differences.append(dict(left=a, right=b, difference_pp=delta.mean(),
                                **percentile(errors[a]-errors[b]), min_run_pp=delta.min(),
                                max_run_pp=delta.max(), left_lower_runs=int((delta < -1e-10).sum()),
                                equal_runs=int((delta.abs() <= 1e-10).sum())))
    boot_n = boot_pass + boot_fail
    prior_loss = np.mean(calibration["training_prior"], axis=0)
    for name, run_losses in calibration.items():
        loss = np.mean(run_losses, axis=0)
        delta = loss-prior_loss
        lo, hi = np.quantile((weights @ delta) / boot_n, [.025,.975])
        brier.append(dict(predictor=name, brier=loss.sum()/len(y), **percentile((weights @ loss)/boot_n),
                          minus_training_prior=delta.sum()/len(y), difference_lower_95=lo,
                          difference_upper_95=hi))
    inspection_rows = []
    for fail_on_pass, pass_on_fail in ((.00, .00), (.05, .20), (.20, .05), (.10, .10)):
        noise_boot, noise_ber = {}, {}
        for name in POLICIES:
            fn, fp = np.mean(families[name], axis=0)
            inspected_pass, inspected_fail = np.mean(checked_by_class[name], axis=0)
            ef_fn, ef_fp = fn + fail_on_pass*inspected_pass, fp + pass_on_fail*inspected_fail
            noise_boot[name] = 50*((weights @ ef_fn)/boot_pass + (weights @ ef_fp)/boot_fail)
            noise_ber[name] = 50*(ef_fn.sum()/pass_n + ef_fp.sum()/fail_n)
            inspection_rows.append(dict(kind="policy", policy=name, comparator="",
                                        assumed_false_reject_on_checked_pass=fail_on_pass,
                                        assumed_false_accept_on_checked_fail=pass_on_fail,
                                        balanced_error_or_delta_pp=noise_ber[name], **percentile(noise_boot[name]),
                                        mean_checked_pass=inspected_pass.sum(), mean_checked_fail=inspected_fail.sum(),
                                        pct_false_accept_of_fail=100*ef_fp.sum()/fail_n,
                                        pct_false_accept_of_released=100*ef_fp.sum()/(pass_n-ef_fn.sum()+ef_fp.sum())))
        for name, comparator in (("nested","uniform"), ("nested","nearest"), ("class_cost","nested")):
            inspection_rows.append(dict(kind="paired_contrast", policy=name, comparator=comparator,
                                        assumed_false_reject_on_checked_pass=fail_on_pass,
                                        assumed_false_accept_on_checked_fail=pass_on_fail,
                                        balanced_error_or_delta_pp=noise_ber[name]-noise_ber[comparator],
                                        **percentile(noise_boot[name]-noise_boot[comparator])))
    result = dict(policy_summary=pd.DataFrame(summaries), paired_contrasts=pd.DataFrame(differences),
                  policy_runs=runs, brier=pd.DataFrame(brier), fold_profile=pd.DataFrame(profiles),
                  queue_overlap=pd.DataFrame(overlaps), inspection_error=pd.DataFrame(inspection_rows))
    for frame in result.values():
        frame.insert(0, "scenario", scenario)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--validation", type=Path, help="Directory holding nested_all_p*_s*.npz and row/run tables")
    parser.add_argument("--out", type=Path, help="Output directory; defaults to external_review under --results")
    args = parser.parse_args()
    base = args.results.resolve()
    out = args.out or base / "external_review"
    if args.validation:
        archive_dir = args.validation.resolve()
    else:
        matches = list(base.glob("*/nested_all_item_scores.csv.gz"))
        if len(matches) != 1:
            parser.error("Specify the unique directory of nested frozen scores using --validation.")
        archive_dir = matches[0].parent
    split = pd.read_csv(base / "split_pampa.csv", keep_default_na=False)
    dev = split.loc[split.split == "dev"].copy()
    partitions = np.load(base / "formal_partitions.npz", allow_pickle=False)
    draws = np.load(base / "formal_draws.npy", mmap_mode="r")
    sources = [base / "split_pampa.csv", base / "formal_partitions.npz", base / "formal_draws.npy",
               archive_dir / "nested_all_item_scores.csv.gz", archive_dir / "nested_all_runs.csv"]
    record_checks = pd.read_csv(sources[3], keep_default_na=False, float_precision="round_trip").groupby(["partition", "seed_index"])
    y = dev.Y.to_numpy()
    assert np.array_equal(dev.scaffold, partitions["scaffold"]) and np.array_equal(y, partitions["y"])
    duplicate = dev.Drug_ID.duplicated(keep=False)
    assert duplicate.sum() == 2 and dev[duplicate].Drug.nunique() == dev[duplicate].Y.nunique() == 1
    inputs, parameters = [], []
    for p, s in np.ndindex(draws.shape[:2]):
        path = archive_dir / f"nested_all_p{p}_s{s}.npz"
        sources.append(path)
        with np.load(path, allow_pickle=False) as data:
            archived = dict(data)
        fold = archived["fold"]
        assert np.array_equal(fold, partitions["folds"][p]) and np.unique(fold[duplicate]).size == 1
        assert np.array_equal(dev.index, archived["source_rows"]) and np.array_equal(y, archived["reference"])
        assert np.array_equal(archived["score"], draws[p,s,:,0])
        prior, calibrated, parameters_fit = calibrate(fold, y, archived)
        parameters.extend(dict(partition=p, seed_index=s, **r) for r in parameters_fit)
        inputs.append((p, s, archived, prior, calibrated, draws[p, s].mean(axis=-1)))
    masks = dict(all_records=np.ones(len(dev), bool), unique_cid_keep_first=~dev.Drug_ID.duplicated("first"),
                 unique_cid_keep_last=~dev.Drug_ID.duplicated("last"))
    tables = defaultdict(list)
    for name, mask in masks.items():
        for key, frame in evaluate(name, np.asarray(mask), dev, inputs, record_checks).items():
            tables[key].append(frame)
    run_table = tables["policy_runs"][0]
    historical = pd.read_csv(sources[4]).query("allocation == 'fold_local'")
    keys = ["partition", "seed_index", "policy"]
    historical["policy"] = historical.policy.replace({"basic_nested": "nested"})
    check = run_table.merge(historical, on=keys)
    assert len(check) == 15*4
    for col in ("false_accepts", "false_rejects", "checks", "balanced_error_pct"):
        np.testing.assert_allclose(check[col+"_x"], check[col+"_y"], atol=1e-8, rtol=0)
    out.mkdir(exist_ok=True, parents=True)
    for key, frames in tables.items():
        pd.concat(frames, ignore_index=True).to_csv(out / f"{key}.csv", index=False, float_format="%.12g")
    pd.DataFrame(parameters).to_csv(out / "calibrator_parameters.csv", index=False)
    duplicates = dev.loc[duplicate, ["Drug_ID", "Y", "scaffold"]].rename_axis("source_row")
    for p in range(5):
        duplicates[f"partition_{p}_fold"] = partitions["folds"][p, duplicate]
    duplicates.to_csv(out / "duplicate_records.csv")
    hashes = {p.relative_to(base).as_posix() if p.is_relative_to(base) else p.name:
              hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    (out / "input_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    (out / "methods.md").write_text(METHODS, encoding="utf-8")
    print(tables["policy_summary"][0].to_string(index=False))
    print(tables["paired_contrasts"][0].to_string(index=False))
    print(tables["brier"][0].to_string(index=False))


METHODS = """# Fold-local replay of frozen development scores

Run `python code/external_review_analysis.py` from the project root with its Python environment. The input hashes identify the frozen development partitions, eight draws, nested predictions and archived item/run validation tables. There are five scaffold partitions, three stochastic model seeds and 15 scoring runs over the same 1,628 records.

The original decision is pass when the single frozen score is at least 0.5. Label 1 denotes recorded pass. The simulation replaces the original decision of a reviewed record by its archived label. At 10% capacity round the total to nearest integer (half up). Allocate floor(Q n_f / N) checks to each outer fold and distribute the remaining slots in descending fractional-remainder order, ties by ascending fold number. Rank independently inside each outer fold, with stable ties by original development order. Uniform review has exact expected inclusion q_f / n_f. Its fractional counts are expectations over random review, not sampled integer runs.

The nearest policy orders by increasing absolute distance from 0.5. The nested policy uses the existing strict inner/outer error ranker and unchanged outer score. The one-feature class-cost baseline fits a logistic regression of the pass label on the logit of clipped [1e-6, 1-1e-6] first-draw score. For each outer fold its calibration pairs come only from the other four folds, scored by inner models excluding the respective inner and outer folds. LogisticRegression uses an intercept, L2 penalty, C=1, lbfgs, tolerance 1e-8 and no tuning. The original decision stays fixed. For initial pass, rank by (1 - calibrated pass probability) / training fail fraction. For initial reject, rank by calibrated pass probability / training pass fraction. This is a post hoc baseline targeted to reduction of balanced error. The label-informed oracle gives priority to actual false accepts of weight 1/N_fail, then actual false rejects of weight 1/N_pass. It bounds attainable BER under these exact assumptions and quotas, and requires knowledge of the outcomes.

BER in percent is 50 (FN/N_pass + FP/N_fail). False rejects are recorded passes rejected. False accepts are recorded fails released. A second denominator for false accepts is all final releases (N_pass - FN + FP). The latter is the ratio of counts aggregated across runs, or the ratio of expected counts for uniform review. All displayed counts average the same 15 replays. Zero checks for the direct policy leaves review yield undefined.

Intervals are the 2.5th and 97.5th percentiles of 1,000 shared bootstrap resamples of scaffold groups with replacement (NumPy default_rng seed 20261126). A group carries all its records, runs, scores and fixed check allocations. Denominators are recomputed in each replicate. Fits, queues, quotas, seeds and partitions are held fixed. Paired intervals use within-resample policy differences. Counts and proportions in policy_summary are mean counts and ratios of mean counts. The Brier calculation averages squared pass-probability errors over records and fits. The reference is the constant pass fraction learned in the corresponding outer-training folds.

The unique-CID sensitivity runs the frozen predictions, rankings and calibrators on one row per development CID and reapportions quota / reranks the resulting outer-fold queue, with both first- and last-occurrence conventions reported. It uses unchanged trained models and scoring functions, including calibration priors. It measures redefinition of the evaluation and selection unit; it does not measure the effect of training de-duplication. Both duplicate records have the same structure, scaffold and reference and are always in the same outer fold. Rows in duplicate_records use zero-based split_pampa.csv data row numbers, excluding its header.

In inspection_error.csv each fixed list is also evaluated under assumed class-specific marginal inspection errors. A reviewed pass is rejected with probability e_pass and a reviewed fail is released with probability e_fail, with inspection decisions always followed. Expected residual FN and FP equal the ideal residuals plus e_pass times the number of checked reference passes and e_fail times the number of checked reference fails. The sensitivity describes mean error under the stated rates. Its intervals vary the sampled scaffold groups, while the two rate assumptions and lists remain fixed. It does not estimate inspection accuracy or batch tail risks.
"""


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
