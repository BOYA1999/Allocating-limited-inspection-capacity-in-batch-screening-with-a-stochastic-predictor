"""Evaluate error-risk calibration before and after three-stage referral.

Run after the frozen predictions, replay tables and nested validation outputs
have been generated. The first run rebuilds four-draw inner prefixes.
"""
import argparse
import hashlib
import importlib
import itertools
from pathlib import Path
import sys
import tempfile

import torch  # Load the Windows runtime before other scientific libraries.
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


def stage_training_module():
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent / "reproduction" / "code"):
        if (candidate / "nested_sensitivity.py").is_file():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            return importlib.import_module("nested_sensitivity")
    raise FileNotFoundError("Keep this script beside nested_sensitivity.py in the reproduction package.")


def stage_inner_features(results_dir):
    nested = stage_training_module()
    base = Path(results_dir)
    rows = np.load(base / "pilot_dev_index.npy", allow_pickle=False)
    split = pd.read_csv(base / "split_pampa.csv", keep_default_na=False)
    np.testing.assert_array_equal(np.flatnonzero(split.split.eq("dev")), rows)
    dev = split.iloc[rows]
    with np.load(base / "formal_partitions.npz", allow_pickle=False) as archive:
        folds, y, groups = archive["folds"], archive["y"], archive["scaffold"]
    np.testing.assert_array_equal(dev.Y, y)
    np.testing.assert_array_equal(dev.scaffold, groups)
    fp = np.load(base / "pilot_X.npy", allow_pickle=False, mmap_mode="r")[rows]
    maccs = np.stack([nested.training.maccs(smiles) for smiles in dev.Drug])
    desc = np.asarray([nested.training.desc(smiles) for smiles in dev.Drug], dtype=np.float32)
    return folds, y, groups, fp, maccs, desc, rows


def stage_inner_draws(features, validation_dir, cache_dir, partition, seed_index):
    nested = stage_training_module()
    torch = nested.torch
    folds, y, groups, fp, maccs, descriptors, rows = features
    fold = folds[partition]
    seed = nested.training.SEEDS[seed_index]
    archive_path = Path(validation_dir) / f"nested_all_p{partition}_s{seed_index}.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["fold"], fold)
        np.testing.assert_array_equal(archive["reference"], y)
        np.testing.assert_array_equal(archive["source_rows"], rows)
        assert int(archive["model_seed"]) == seed
        first = archive["inner_score"]
    digest = hashlib.sha256()
    for arr in (fold, y, fp, maccs, descriptors, rows, first):
        digest.update(np.ascontiguousarray(arr).tobytes())
    digest.update(Path(nested.training.__file__).read_bytes())
    key = digest.hexdigest()
    path = Path(cache_dir) / f"p{partition}_s{seed_index}.npz"
    def validate(draws):
        assert draws.shape == (len(np.unique(fold)), len(fold), 4)
        assert np.array_equal(draws[:, :, 0], first, equal_nan=True), "First draw disagrees with nested archive"
        finite = np.isfinite(first)
        assert np.array_equal(finite, fold[None,:] != np.arange(5)[:,None])
        assert np.isfinite(draws[finite]).all() and np.isnan(draws[~finite]).all()
        assert np.all((draws[finite] >= 0) & (draws[finite] <= 1))
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if str(cache["inputs_sha256"]) != key:
                raise ValueError(f"Stale staged-prefix cache: {path}")
            draws = cache["inner_draws"]
            validate(draws)
            return draws
    draws = np.full((*first.shape, 4), np.nan, dtype=np.float32)
    with threadpool_limits(limits=2):
        for a, b in itertools.combinations(range(5), 2):
            train = (fold != a) & (fold != b)
            assert set(groups[train]).isdisjoint(groups[~train])
            center = descriptors[train].mean(axis=0)
            scale = descriptors[train].std(axis=0) + 1e-6
            def feature_matrix(mask):
                return np.hstack([fp[mask], maccs[mask],
                                  (descriptors[mask] - center) / scale]).astype(np.float32)
            training_seed = seed + 100*(a+1) + b+1
            net, _ = nested.training.train_mlp(feature_matrix(train), y[train].astype(np.float32), training_seed)
            net.train()
            for outer, inner in ((a,b), (b,a)):
                target = fold == inner
                torch.manual_seed(seed + 10000 + 100*(a+1) + 10*(b+1) + inner)
                inputs = torch.from_numpy(feature_matrix(target))
                with torch.no_grad():
                    for d in range(4):
                        draws[outer,target,d] = torch.sigmoid(net(inputs)).numpy()
                np.testing.assert_array_equal(draws[outer,target,0], first[outer,target])
            print(f"Validated pair {a},{b} P{partition} seed {seed_index}", flush=True)
    validate(draws)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temp = Path(stream.name)
        np.savez_compressed(stream, inner_draws=draws, inputs_sha256=key, partition=partition, seed_index=seed_index)
    temp.replace(path)
    return draws



def historical_stage_masks(risks):
    """Recover the A.3 referral stage before overflow receives a fourth call."""
    first_low, first_high = np.quantile(risks[1], [.60, .90])
    reached_two = (risks[1] > first_low) & (risks[1] < first_high)
    second_low, second_high = np.quantile(risks[2][reached_two], [.60, .90])
    reached_four = reached_two & (risks[2] > second_low) & (risks[2] < second_high)
    queued = {
        1: risks[1] >= first_high,
        2: reached_two & (risks[2] >= second_high),
        4: reached_four & (risks[4] > np.quantile(risks[4][reached_four], .60)),
    }
    reached = {1: np.ones(len(risks[1]), dtype=bool), 2: reached_two, 4: reached_four}
    return reached, queued


def run_historical_stage(results, out, replay_module):
    """Evaluate the original pooled full ranker at 163 checks from archived draws."""
    results, out = Path(results), Path(out)
    with np.load(results / "formal_partitions.npz") as frozen:
        folds = frozen["folds"]
        y = frozen["y"].astype(bool)
        _, families = np.unique(frozen["scaffold"], return_inverse=True)
    sequence = np.load(results / "formal_draws.npy", mmap_mode="r")
    dev = np.load(results / "pilot_dev_index.npy")
    fp = np.load(results / "pilot_X.npy", mmap_mode="r")[dev]
    sims = replay_module.nearest_training_similarity(fp, folds)
    archive_paths = [results / "replay" / "policy_runs.csv"]
    archive_paths.extend(sorted(results.glob("*/policy_runs.csv")))
    for path in dict.fromkeys(archive_paths):
        if not path.exists():
            continue
        archive = pd.read_csv(path)
        if {"policy", "quota_pct", "partition", "seed"}.issubset(archive.columns):
            archive = archive.loc[(archive.policy == "adaptive_full") & (archive.quota_pct == 10)]
            if len(archive) == sequence.shape[0] * sequence.shape[1]:
                break
    else:
        raise FileNotFoundError("No policy_runs.csv with matching archived adaptive_full rows at 10% quota")
    archive = archive.set_index(["partition", "seed"], verify_integrity=True)
    stages = (1, 2, 4)
    bins, by_family, runs = {}, {}, []
    family_count = int(families.max())+1
    q = round(.10*len(y))

    def collect(population, stage, mask, probability, error):
        key = (population, stage)
        ids = families[mask]
        risk, obs = probability[mask], error[mask].astype(float)
        brier = (risk-obs)**2
        totals = by_family.setdefault(key, np.zeros((4, family_count)))
        for row, values in enumerate((np.ones(len(ids)), risk, obs, brier)):
            totals[row] += np.bincount(ids, weights=values, minlength=family_count)
        bin_index = np.minimum((risk*10).astype(int), 9)
        for i in np.unique(bin_index):
            part = bin_index == i
            totals_bin = bins.setdefault((*key, i), np.zeros(4))
            totals_bin += [part.sum(), risk[part].sum(), obs[part].sum(), brier[part].sum()]

    for p, s in np.ndindex(sequence.shape[:2]):
        draws = sequence[p, s]
        means = {t: draws[:, :t].mean(axis=1) for t in stages}
        spreads = {t: draws[:, :t].std(axis=1, ddof=1) if t > 1 else np.zeros(len(y)) for t in stages}
        risks = {t: replay_module.observer(means[t], spreads[t], sims[p], folds[p], y, t, "full")[0]
                 for t in stages}
        reached, queued = historical_stage_masks(risks)
        queue = queued[1] | queued[2] | queued[4]
        assert sum(int(queued[t].sum()) for t in stages) == queue.sum()
        referral_risk = np.select([queued[t] for t in stages], [risks[t] for t in stages], default=np.nan)
        referral_mean = np.select([queued[t] for t in stages], [means[t] for t in stages], default=np.nan)
        order = np.flatnonzero(queue)
        selected = np.zeros(len(y), dtype=bool)
        selected[order[np.argsort(-referral_risk[order], kind="stable")[:q]]] = True
        action, checked, calls, billed = replay_module.adaptive_plan(means, risks, q)
        np.testing.assert_array_equal(selected, checked)
        routed_calls = np.where(reached[4], 4, np.where(reached[2], 2, 1))
        routed_calls[queue & ~checked] = 4
        np.testing.assert_array_equal(routed_calls, calls)
        np.testing.assert_array_equal(action, np.select([calls == t for t in stages],
                                                        [means[t] >= .5 for t in stages], default=False))
        fn = int((~action & y & ~checked).sum())
        fa = int((action & ~y & ~checked).sum())
        fix_fn = int((~action & y & checked).sum())
        fix_fa = int((action & ~y & checked).sum())
        row = archive.loc[(p,s)]
        np.testing.assert_allclose([fn,fa,fix_fn,fix_fa,checked.sum(),calls.mean(),billed.mean()],
                                   row[["fn","fp","fix_fn","fix_fp","checked","calls","legacy_charge"]].to_numpy(float),
                                   rtol=0, atol=1e-8)
        for t in stages:
            err = (means[t] >= .5) != y
            collect("reached", t, reached[t], risks[t], err)
            collect("queued", t, queued[t], risks[t], err)
            collect("selected", t, queued[t] & checked, risks[t], err)
        ref_error = (referral_mean >= .5) != y
        for name, mask in (("queued", queue), ("selected", checked), ("overflow", queue & ~checked)):
            collect(name, "mixed", mask, referral_risk, ref_error)
        runs.append(dict(partition=p, seed=s, queue=int(queue.sum()), checked=int(checked.sum()), residual_fr=fn,
                         residual_fa=fa, corrected_fr=fix_fn, corrected_fa=fix_fa,
                         total_calls=int(calls.sum()), actual_calls_per_item=calls.mean(),
                         all_checked_billed_four_calls_per_item=billed.mean(),
                         balanced_error_pct=50*(fn/y.sum()+fa/(~y).sum()), archived_counts_and_calls_match=True))
    rng = np.random.default_rng(20261126)
    weights = np.stack([np.bincount(rng.integers(family_count, size=family_count), minlength=family_count)
                        for _ in range(1000)])
    summary = []
    for (population, stage), matrix in by_family.items():
        count, predicted, observed, sqerr = matrix.sum(axis=1)
        count_rep, predicted_rep, observed_rep, _ = (weights @ matrix.T).T
        valid = count_rep > 0
        lo, hi = np.quantile((observed_rep[valid]-predicted_rep[valid])/count_rep[valid], [.025,.975])
        summary.append(dict(population=population, stage=stage, total_item_fits=int(count),
                            mean_n_per_fit=count/len(runs), mean_risk=predicted/count,
                            observed_error=observed/count, observed_minus_risk=(observed-predicted)/count,
                            gap_low=lo, gap_high=hi, brier=sqerr/count))
    binned = []
    for (population, stage, i), (count, pred, obs, brier) in bins.items():
        binned.append(dict(population=population, stage=stage, bin_left=i/10, bin_right=(i+1)/10,
                           total_item_fits=int(count), mean_risk=pred/count, observed_error=obs/count,
                           brier=brier/count))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("calibration", summary), ("bins", binned), ("runs", runs)):
        pd.DataFrame(rows).to_csv(out / f"stage_historical_{name}.csv", index=False, float_format="%.12g")


ROOT = Path(__file__).resolve().parents[1]
STEPS = (1, 2, 4)


def model_inputs(sequence, similarity):
    means, features = {}, {}
    for t in STEPS:
        prefix = sequence[:, :t]
        score = prefix.mean(1)
        spread = prefix.std(1, ddof=1) if t > 1 else np.zeros(len(prefix))
        means[t] = score
        features[t] = np.column_stack([np.abs(score-.5), similarity, np.full(len(score), t), score, spread])
    return means, features


def fit_risk(X, labels, target):
    ranker = LogisticRegression(C=1.0, max_iter=3000)
    ranker.fit(X, labels)
    return ranker.predict_proba(target)[:, 1]


def offset(raw, labels):
    logits = logit(np.clip(raw, 1e-9, 1-1e-9))
    return brentq(lambda b: (expit(logits+b)-labels).sum()+b, -40., 40.)


def fit_fold(inner, train_similarity, train_y, train_id, outer, outer_similarity):
    train_mean, train_x = model_inputs(inner, train_similarity)
    means, outer_x = model_inputs(outer, outer_similarity)
    held_risk, inner_risk = {}, {}
    for t in STEPS:
        error = (train_mean[t] >= .5) != train_y
        held_risk[t] = fit_risk(train_x[t], error, outer_x[t])
        inner_risk[t] = np.empty(len(error))
        for fold in np.unique(train_id):
            held = train_id == fold
            inner_risk[t][held] = fit_risk(train_x[t][~held], error[~held], train_x[t][held])
    train_queued = {t: np.zeros(len(train_id), bool) for t in STEPS}
    for k in np.unique(train_id):
        mask = train_id == k
        _, admitted = historical_stage_masks({t: inner_risk[t][mask] for t in STEPS})
        for t in STEPS:
            train_queued[t][mask] = admitted[t]
    adjusted, params = {}, []
    for t in STEPS:
        selected = train_queued[t]
        error = ((train_mean[t] >= .5) != train_y)[selected]
        b = offset(inner_risk[t][selected], error)
        adjusted[t] = expit(logit(np.clip(held_risk[t], 1e-9, 1-1e-9)) + b)
        params.append(dict(stage=t, train_admitted=selected.sum(), training_errors=error.sum(), offset=b))
    return means, held_risk, adjusted, params


def pack_stages(reached, queued, values):
    last = np.ones(len(reached[1]), dtype=int)
    for t in STEPS:
        last[reached[t]] = t
    scores = np.choose(np.searchsorted(STEPS, last), [values[t] for t in STEPS])
    admitted = np.logical_or.reduce([queued[t] for t in STEPS])
    return last, admitted, scores


def select(scores, candidates, quota):
    rows = np.flatnonzero(candidates)
    checks = np.zeros(len(scores), dtype=bool)
    checks[rows[np.argsort(-scores[rows], kind="stable")[:quota]]] = True
    return checks


def match_calls(last, scores, admitted, raw_checked):
    # An early referral avoids three or two calls versus an overflow decision.
    ordered, cumulative = {}, {}
    for t in STEPS:
        rows = np.flatnonzero(admitted & (last == t))
        ordered[t] = rows[np.argsort(-scores[rows], kind="stable")]
        cumulative[t] = np.r_[0., np.cumsum(scores[ordered[t]])]
    target = int((4-last[raw_checked]).sum())
    quota = int(raw_checked.sum())
    best_value, best = -np.inf, None
    for n1 in range(min(quota, len(ordered[1]))+1):
        remainder = target - 3*n1
        if remainder < 0 or remainder % 2:
            continue
        n2 = remainder//2
        n4 = quota-n1-n2
        if n2 > len(ordered[2]) or n4 < 0 or n4 > len(ordered[4]):
            continue
        value = cumulative[1][n1]+cumulative[2][n2]+cumulative[4][n4]
        if value > best_value:
            best_value, best = value, (n1,n2,n4)
    assert best is not None
    out = np.zeros(len(scores), bool)
    for t, qty in zip(STEPS, best):
        out[ordered[t][:qty]] = True
    assert out.sum()==quota and int((4-last[out]).sum())==target
    return out


def diagnose(p, s, k, ids, y, means, raw, adjusted, q):
    reached, queued = historical_stage_masks(raw)
    last, admitted, raw_priority = pack_stages(reached, queued, raw)
    _, _, adjusted_priority = pack_stages(reached, queued, adjusted)
    entry_error = np.choose(np.searchsorted(STEPS, last), [(means[t] >= .5) != y for t in STEPS])
    raw_checked = select(raw_priority, admitted, q)
    checks = dict(raw=raw_checked, adjusted=select(adjusted_priority, admitted, q),
                  adjusted_equal_calls=match_calls(last, adjusted_priority, admitted, raw_checked))
    masks, populations = [], []
    for name, checked in checks.items():
        spent = np.where(admitted & ~checked, 4, last)
        action = np.choose(np.searchsorted(STEPS, spent), [means[t] >= .5 for t in STEPS])
        masks.append(pd.DataFrame(dict(partition=p, seed_index=s, outer_fold=k, dev_index=ids, policy=name,
                                       checks=checked, calls=spent, false_reject=(~action)&(y==1)&(~checked),
                                       false_accept=action&(y==0)&(~checked), entry_errors_checked=checked&entry_error,
                                       overflow_errors_checked=checked&((means[4]>=.5)!=y),
                                       shared=checked & raw_checked, entry_stage=last)))
    for t in STEPS:
        error = (means[t] >= .5) != y
        for pop, mask in (("reached", reached[t]), ("admitted", queued[t])):
            populations.append(pd.DataFrame(dict(partition=p, seed_index=s, outer_fold=k, dev_index=ids[mask],
                                                 population=pop, stage=t, error=error[mask], raw=raw[t][mask],
                                                 adjusted=adjusted[t][mask])))
    populations.append(pd.DataFrame(dict(partition=p, seed_index=s, outer_fold=k, dev_index=ids[admitted],
                                         population="mixed_queue", stage=0, error=entry_error[admitted],
                                         raw=raw_priority[admitted],adjusted=adjusted_priority[admitted])))
    return pd.concat(populations), pd.concat(masks)


def summarize(pops, policies, group, y, runs, out):
    gids, inv = np.unique(group, return_inverse=True)
    rng = np.random.default_rng(20261126)
    G = len(gids)
    weights = np.stack([np.bincount(rng.integers(G,size=G),minlength=G) for _ in range(1000)]).astype(float)
    def gr(ids, values):
        return np.bincount(inv[ids], weights=np.asarray(values,dtype=float), minlength=G)
    pos, neg = weights @ gr(np.arange(len(y)), y), weights @ gr(np.arange(len(y)), 1-y)
    assert min(pos.min(), neg.min())>0
    def bounds(v):
        return np.quantile(v, [.025,.975])
    descriptions, bins = [], []
    for (population, stage), frame in pops.groupby(["population","stage"],sort=False):
        ids = frame.dev_index.to_numpy()
        nums = weights @ gr(ids,np.ones(len(ids)))
        eligible = nums>0
        for version in ("raw","adjusted"):
            err = frame.error.to_numpy(dtype=float)
            risk = frame[version].to_numpy()
            delta = err-risk
            lo, hi = bounds((weights @ gr(ids,delta))[eligible]/nums[eligible])
            squared=delta**2
            raw_squared=(err-frame.raw.to_numpy())**2
            change=squared-raw_squared
            blo,bhi=bounds((weights @ gr(ids,change))[eligible]/nums[eligible])
            descriptions.append(dict(population=population, stage=stage, score=version,
                                     runs=runs, scored_records=len(ids), mean_count_per_run=len(ids)/runs,
                                     mean_predicted_error=risk.mean(), observed_error=err.mean(),
                                     observed_minus_predicted=delta.mean(), gap_lower95=lo,gap_upper95=hi,
                                     conditional_brier=squared.mean(),brier_minus_raw=change.mean(),
                                     brier_delta_lower95=blo,brier_delta_upper95=bhi))
            bin_id=np.minimum((risk*10).astype(int),9)
            for j in np.unique(bin_id):
                part=bin_id==j
                bins.append(dict(population=population,stage=stage,score=version,bin_left=j/10,
                                 bin_right=(j+1)/10,scored_records=part.sum(),
                                 mean_predicted_error=risk[part].mean(),observed_error=err[part].mean()))
    pd.DataFrame(descriptions).to_csv(out/"stage_calibration.csv",index=False,float_format="%.10g")
    pd.DataFrame(bins).to_csv(out/"stage_calibration_bins.csv",index=False,float_format="%.10g")
    run_table = policies.groupby(["partition","seed_index","policy"],as_index=False).agg(
        checks=("checks","sum"), calls=("calls","sum"), false_rejects=("false_reject","sum"),
        false_accepts=("false_accept","sum"), shared_with_raw=("shared","sum"),
        errors_at_referral_corrected=("entry_errors_checked","sum"), four_call_errors_selected=("overflow_errors_checked","sum"))
    run_table["balanced_error_pct"] = 50*(run_table.false_rejects/y.sum()+run_table.false_accepts/(1-y).sum())
    run_table.to_csv(out/"stage_policy_runs.csv",index=False,float_format="%.10g")
    metrics = ["checks","calls","false_rejects","false_accepts","balanced_error_pct","shared_with_raw",
               "errors_at_referral_corrected","four_call_errors_selected"]
    agg = run_table.groupby("policy")[metrics].mean()
    ber_boot, corrected_boot, summary = {}, {}, []
    for name, frame in policies.groupby("policy"):
        ids=frame.dev_index.to_numpy()
        ber_boot[name]=50*((weights @ gr(ids,frame.false_reject))/pos+(weights @ gr(ids,frame.false_accept))/neg)/runs
        corrected_boot[name] = (weights @ gr(ids,frame.entry_errors_checked))/runs
    for name, row in agg.iterrows():
        lo, hi=bounds(ber_boot[name]-ber_boot["raw"])
        dlo,dhi=bounds(corrected_boot[name]-corrected_boot["raw"])
        blo,bhi=bounds(ber_boot[name])
        summary.append(dict(policy=name,runs=runs,**row.to_dict(),ber_lower95=blo,ber_upper95=bhi,
                            delta_ber_pp=row.balanced_error_pct-agg.loc["raw","balanced_error_pct"],
                            delta_lower95=lo,delta_upper95=hi,
                            delta_corrected=row.errors_at_referral_corrected-agg.loc["raw","errors_at_referral_corrected"],
                            delta_corrected_lower95=dlo,delta_corrected_upper95=dhi))
    pd.DataFrame(summary).to_csv(out/"stage_policy_summary.csv",index=False,float_format="%.10g")
    selected=policies[policies.checks].groupby(["policy","entry_stage"]).size().div(runs).rename("mean_checked")
    selected.to_csv(out/"stage_selection_by_prefix.csv",float_format="%.10g")


def stage_main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--validation",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--partitions",type=int,nargs="+",default=list(range(5)))
    parser.add_argument("--seed-indices",type=int,nargs="+",default=[0,1,2])
    parser.add_argument("--skip-historical",action="store_true")
    args=parser.parse_args()
    base=args.results.resolve()
    validation=args.validation
    if validation is None:
        matches=list(base.glob("*/nested_all_item_scores.csv.gz"))
        if len(matches)!=1:
            parser.error("Provide --validation to locate the nested archive.")
        validation=matches[0].parent
    out=args.out or base/"external_review"
    cache=args.cache or base/"stage_inner_cache"
    out.mkdir(parents=True,exist_ok=True)
    features=stage_inner_features(base)
    folds,y,group=features[:3]
    replay=stage_training_module().replay
    if not args.skip_historical:
        run_historical_stage(base,out,replay)
    draws=np.load(base/"formal_draws.npy",mmap_mode="r")
    all_pop,lists,params=[],[],[]
    for p in args.partitions:
        f=folds[p]
        nums=np.bincount(f)
        allocation, remainder=np.divmod(163*nums,len(f))
        allocation[np.argsort(-remainder,kind="stable")[:163-allocation.sum()]]+=1
        for s in args.seed_indices:
            inn=stage_inner_draws(features,validation,cache,p,s)
            with np.load(validation/f"nested_all_p{p}_s{s}.npz",allow_pickle=False) as z:
                assert np.array_equal(z["fold"],f) and np.array_equal(z["reference"],y)
                np.testing.assert_array_equal(inn[:,:,0],z["inner_score"])
                np.testing.assert_array_equal(draws[p,s,:,0],z["score"])
                sim_in,sim_out=z["inner_similarity"],z["similarity"]
            for k in range(5):
                train=f!=k
                assert not set(group[train]).intersection(group[~train])
                means,raw,adj,pars=fit_fold(inn[k,train,:],sim_in[k,train],y[train],f[train],
                                             draws[p,s,~train,:4],sim_out[~train])
                records,policy=diagnose(p,s,k,np.flatnonzero(~train),y[~train],means,raw,adj,allocation[k])
                oracle_decision,oracle_mask,oracle_spent,_=replay.adaptive_plan(means,raw,allocation[k])
                baseline=policy[policy.policy=="raw"]
                np.testing.assert_array_equal(oracle_mask,baseline.checks)
                np.testing.assert_array_equal(oracle_spent,baseline.calls)
                np.testing.assert_array_equal((~oracle_mask)&oracle_decision&(y[~train]==0),baseline.false_accept)
                np.testing.assert_array_equal((~oracle_mask)&(~oracle_decision)&(y[~train]==1),baseline.false_reject)
                all_pop.append(records)
                lists.append(policy)
                params.extend(dict(partition=p, seed_index=s, outer_fold=k, **z) for z in pars)
            print("Completed strict stage fits for partition",p,"seed index",s,flush=True)
    summarize(pd.concat(all_pop),pd.concat(lists),group,y.astype(int),len(args.partitions)*len(args.seed_indices),out)
    pd.DataFrame(params).to_csv(out/"stage_calibrator_parameters.csv",index=False,float_format="%.10g")
    (out/"stage_methods.md").write_text(STAGE_METHODS+"\nPartitions: "+str(args.partitions)+
                                      ". Seed indices: "+str(args.seed_indices)+".\n",encoding="utf-8")


STAGE_METHODS = """# Calibration after sequential routing

The historical whole-batch tables use the original full-ranker and route, retaining its indirect training dependence for numerical validation. The post hoc stage_calibration and stage_policy tables use independent outer-fold queues. Corresponding base networks and error rankers never train on the outer evaluation fold. Quotas sum to 163 using largest remainders.

The full ranker uses threshold distance, training similarity, prefix size, mean and sample standard deviation (zero at stage 1) in a C=1 L2 logistic error model. Outer cases receive their frozen outer scores. For ranker training a base network excludes both outer fold and scored inner fold; the first draw must reproduce every archived inner score exactly. Additional dropout draws continue within that excluded pair. Inside the outer-training set, each inner fold also holds out its labels from its own error ranker fit before being routed independently. These internal training values may be interdependent; the entire outer evaluation fold is excluded throughout. The outer risk ranker fits all available inner training data. Each untouched outer fold routes by the original 60/10/30 and final 60/40 quantiles. The original adaptive_plan implementation independently checks its raw masks, call charges and terminal errors.

Reached denotes cases entering a stage after earlier sorting. Admitted denotes that stage's additions to the final queue. Stage forecasts predict disagreement between prefix decisions (pass threshold 0.5) and the archived reference. A mixed queue stacks admissions at referral. Brier and the signed gap (observed minus predicted error rate) target these decisions. The four-call fallback used for unchecked overflow can differ from the entry-stage decision.

Each admission stage receives a training-only logistic intercept adjustment, leaving the slope fixed at one. The objective is binomial negative log likelihood plus b²/2, with no tuning. Only admitted, cross-fitted outer-training records enter the adjustment. Adjusted risks evaluated outside admissions are extrapolations. Raw routing, queue membership and the 163 slots stay fixed. The unrestricted adjusted list sorts the mixed queue by adjusted risk. The equal-calls adjusted list additionally matches actual calls in each fold, maximizing the adjusted level of risk selected among feasible integer counts at stages 1/2/4. Each selected stage-1 or stage-2 item saves three or two calls relative to overflow. Stable source order handles within-stage ties. With a known state after checking, residual balanced error also accounts for overflow four-call decisions. These diagnostics describe calibration-in-the-large and Brier accuracy; subgroup agreement over the full risk scale requires more data.

Paired 95% percentile intervals jointly resample complete scaffold groups 1,000 times with the same samples across fits (NumPy default_rng 20261126). Scores, route, offsets and lists are held fixed. Brier concerns the error indicator rather than the pass label. Counts and costs average fits on the same records.
"""


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        stage_main()
