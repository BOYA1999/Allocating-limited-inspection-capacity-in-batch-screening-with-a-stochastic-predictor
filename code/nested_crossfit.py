"""Post hoc nested cross-fitting across all five development partitions and three seeds.

Reuses the first sensitivity run, caches subsequent runs and reports whole-batch
and within-fold allocations with the same family draws used in the original replay.
Call from the project Python environment. No held-out observations enter this analysis.
"""
import importlib
import itertools
import json
from pathlib import Path
import time

single = importlib.import_module("nested_sensitivity")
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

SOURCE, OUT = single.SOURCE, single.OUT
SEEDS = single.training.SEEDS
POLICIES = ("direct", "uniform", "nearest", "basic_original", "basic_nested")


def write_json(path, obj):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def quota_vector(fold):
    ideal = single.Q * np.bincount(fold) / len(fold)
    quotas = np.floor(ideal).astype(int)
    order = np.argsort(-(ideal - quotas), kind="stable")
    quotas[order[:single.Q - quotas.sum()]] += 1
    return quotas


def first_run(fold, frozen, similarity, original, y):
    items = pd.read_csv(OUT / "nested_item_scores.csv", float_precision="round_trip", keep_default_na=False)
    inner = pd.read_csv(OUT / "nested_inner_oof.csv", float_precision="round_trip")
    first = json.loads((OUT / "nested_summary.json").read_text(encoding="utf-8"))
    assert np.array_equal(items.dev_index, np.arange(len(y))) and np.array_equal(items.reference, y)
    assert np.array_equal(items.outer_fold, fold) and np.array_equal(items.one_call_score, frozen)
    assert np.allclose(items.original_basic_risk, original, rtol=0, atol=1e-12)
    assert np.array_equal(items.outer_train_similarity, similarity)
    inner_score = np.full((5,len(y)), np.nan, dtype=np.float32)
    inner_sim = np.full_like(inner_score, np.nan)
    ix = (inner.outer_fold.to_numpy(), inner.dev_index.to_numpy())
    inner_score[ix] = inner.one_call_score
    inner_sim[ix] = inner.similarity_to_training
    coef = np.array([[r["intercept"], *r["coef"]] for r in first["outer_rankers"]])
    return items.nested_basic_risk.to_numpy(), inner_score, inner_sim, coef


def fit_inner(fold, y, groups, frozen, similarities, outer_sim, fp, maccs, descriptors, seed):
    inner_score = np.full((5,len(y)), np.nan, dtype=np.float32)
    inner_sim = np.full_like(inner_score, np.nan)
    for a, b in itertools.combinations(range(5), 2):
        train = (fold != a) & (fold != b)
        assert set(groups[train]).isdisjoint(groups[~train])
        mu = descriptors[train].mean(axis=0)
        sd = descriptors[train].std(axis=0) + 1e-6
        def make_x(mask):
            return np.hstack([fp[mask], maccs[mask], (descriptors[mask]-mu)/sd]).astype(np.float32)
        training_seed = seed + 100*(a+1) + b+1
        net, _ = single.training.train_mlp(make_x(train), y[train].astype(np.float32), training_seed)
        net.train()
        for outer, inner in ((a,b),(b,a)):
            target = fold == inner
            torch.manual_seed(seed + 10000 + 100*(a+1) + 10*(b+1) + inner)
            with torch.no_grad():
                inner_score[outer,target] = torch.sigmoid(net(torch.from_numpy(make_x(target)))).numpy()
            inner_sim[outer,target] = similarities[np.ix_(target, train)].max(axis=1)
    risk = np.empty(len(y), dtype=float)
    coef = np.empty((5,4), dtype=float)
    for outer in range(5):
        valid = fold != outer
        assert np.array_equal(np.isfinite(inner_score[outer]), valid)
        assert np.array_equal(np.isfinite(inner_sim[outer]), valid)
        assert set(groups[valid]).isdisjoint(groups[~valid])
        train_score, train_sim = inner_score[outer,valid], inner_sim[outer,valid]
        ranker = LogisticRegression(C=1.0, max_iter=3000)
        ranker.fit(single.features(train_score, train_sim), (train_score >= 0.5) != y[valid])
        coef[outer] = [ranker.intercept_[0], *ranker.coef_[0]]
        risk[~valid] = ranker.predict_proba(single.features(frozen[~valid], outer_sim[~valid]))[:,1]
    return risk, inner_score, inner_sim, coef


def score_lists(fold, quotas, scores):
    return {"direct": np.zeros(len(fold)), "uniform": (quotas / np.bincount(fold))[fold],
            **{policy: single.inspect_top(value, fold, quotas) for policy,value in scores.items()}}


def check_and_summarize(p, s, fold, frozen, outer_sim, original, nested, groups, y, historical):
    vectors = {"nearest": -np.abs(frozen - .5), "basic_original": original, "basic_nested": nested}
    local = score_lists(fold, quota_vector(fold), vectors)
    pooled = score_lists(np.zeros(len(y), dtype=int), np.array([single.Q]), vectors)
    gid = np.unique(groups, return_inverse=True)[1]
    items = pd.DataFrame({"partition": p, "seed_index": s, "model_seed": SEEDS[s], "dev_index": np.arange(len(y)),
                          "outer_fold": fold, "reference": y, "one_call_score": frozen, "initial_pass": frozen >= .5,
                          "outer_train_similarity": outer_sim, "original_basic_risk": original, "nested_basic_risk": nested})
    fn = (y == 1) & (frozen < .5)
    fp = (y == 0) & (frozen >= .5)
    rows, family_errors = [], {}
    for allocation, masks in (("pooled", pooled), ("fold_local", local)):
        overlap = int(np.sum(masks["basic_original"] & masks["basic_nested"]))
        for key, mask in masks.items():
            items[allocation + "_" + key] = mask
            resid_fn, resid_fp = fn * (1.-mask), fp * (1.-mask)
            ncheck = int(round(mask.sum()))
            assert ncheck == (0 if key == "direct" else single.Q)
            err = 50 * (resid_fn.sum() / (y == 1).sum() + resid_fp.sum() / (y == 0).sum())
            rows.append(dict(partition=p, seed_index=s, model_seed=SEEDS[s], allocation=allocation,
                             policy=key, balanced_error_pct=err, false_rejects=resid_fn.sum(),
                             false_accepts=resid_fp.sum(), checks=ncheck, original_nested_overlap=overlap))
            family_errors[allocation, key] = [np.bincount(gid, weights=resid_fn), np.bincount(gid, weights=resid_fp)]
            aliases = {"direct":"direct1", "uniform":"random1", "nearest":"near1", "basic_original":"basic1"}
            if allocation == "pooled" and key in aliases:
                r = historical.loc[(p,s,aliases[key],0 if key == "direct" else 10)]
                assert np.allclose([err, resid_fn.sum(), resid_fp.sum(), ncheck],
                                   [100*r.loss, r.fn, r.fp, r.checked], rtol=0, atol=1e-6), (p,s,key)
    return rows, items, family_errors


def aggregate(y, groups, run_table, family_errors):
    gid = np.unique(groups, return_inverse=True)[1]
    n_groups = int(gid.max()+1)
    rng = np.random.default_rng(single.SEED)
    # The original engineering replay drew family indices using this exact sequence.
    boot = np.stack([np.bincount(rng.integers(n_groups,size=n_groups),minlength=n_groups) for _ in range(1000)])
    num_pass = boot @ np.bincount(gid, weights=y == 1)
    num_fail = boot @ np.bincount(gid, weights=y == 0)
    assert num_pass.min() > 0 and num_fail.min() > 0
    out = {}
    for method in ("pooled","fold_local"):
        policies, boot_error, differences = {}, {}, {}
        selected = run_table[run_table.allocation == method]
        for policy in POLICIES:
            subset = selected[selected.policy == policy]
            policies[policy] = subset[["balanced_error_pct","false_rejects","false_accepts","checks"]].mean().to_dict()
            mean_fn, mean_fp = np.mean(family_errors[method,policy],axis=0)
            boot_error[policy] = 50*((boot @ mean_fn)/num_pass + (boot @ mean_fp)/num_fail)
            policies[policy]["conditional_95_ci_pct"] = np.quantile(boot_error[policy],[.025,.975]).tolist()
        for left,right in (("basic_original","uniform"),("basic_nested","uniform"),("uniform","basic_nested"),
                           ("uniform","basic_original"),("nearest","uniform"),("basic_nested","nearest"),
                           ("basic_original","nearest"),("basic_nested","basic_original")):
            d = (selected[selected.policy==left].set_index(["partition","seed_index"]).balanced_error_pct -
                 selected[selected.policy==right].set_index(["partition","seed_index"]).balanced_error_pct)
            differences[left+"_minus_"+right] = {
                "difference_pp": float(d.mean()), "conditional_95_ci_pp": np.quantile(
                    boot_error[left]-boot_error[right],[.025,.975]).tolist(),
                "across_run_range_pp":[float(d.min()),float(d.max())], "left_lower_runs":int((d<0).sum()),
                "equal_runs":int((d==0).sum())}
        overlaps = selected[selected.policy=="basic_nested"].original_nested_overlap
        out[method] = {"policies":policies, "differences":differences, "mean_original_nested_overlap":float(overlaps.mean()),
                       "range_original_nested_overlap":[int(overlaps.min()),int(overlaps.max())]}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source_rows = np.load(SOURCE / "pilot_dev_index.npy")
    df = pd.read_csv(SOURCE / "split_pampa.csv",keep_default_na=False)
    assert np.array_equal(source_rows,np.flatnonzero(df.split=="dev"))
    dev = df.iloc[source_rows].reset_index(drop=True)
    data = np.load(SOURCE / "formal_partitions.npz",allow_pickle=False)
    folds, y, groups = data["folds"], data["y"].astype(int), dev.scaffold.to_numpy()
    assert np.array_equal(groups,data["scaffold"]) and np.array_equal(dev.Y,y)
    fp = np.load(SOURCE / "pilot_X.npy",mmap_mode="r")[source_rows]
    maccs = np.stack([single.training.maccs(s) for s in dev.Drug])
    descriptors = np.array([single.training.desc(s) for s in dev.Drug], dtype=np.float32)
    similarities = single.similarity_matrix(fp)
    draws = np.load(SOURCE / "formal_draws.npy",mmap_mode="r")
    historical = pd.read_csv(SOURCE / "replay/policy_runs.csv").set_index(["partition","seed","policy","quota_pct"])
    archive_log = json.loads((SOURCE/"formal_train_log.json").read_text())["per_run"]
    inputs = ["formal_partitions.npz","formal_draws.npy","pilot_X.npy","pilot_dev_index.npy","split_pampa.csv"]
    hashes = {name:single.input_hash(SOURCE/name) for name in inputs}
    code_hash = single.input_hash(Path(__file__).resolve())
    all_rows, all_items, all_clusters, progress = [], [], {}, []
    progress_path = OUT / "nested_all_progress.json"
    for p,fold in enumerate(folds):
        assert pd.DataFrame({"g":groups,"f":fold}).groupby("g").f.nunique().max()==1
        sims = np.empty(len(y),dtype=np.float32)
        for k in range(5):
            target = fold == k
            sims[target] = similarities[np.ix_(target,~target)].max(axis=1)
        for s,seed in enumerate(SEEDS):
            start = time.monotonic()
            frozen = draws[p,s,:,0]
            assert any(v["p"]==p and v["s"]==s and v["auc_1draw"]==round(roc_auc_score(y,frozen),4) for v in archive_log)
            original,_ = single.replay.observer(frozen,np.zeros(len(y)),sims,fold,y,1,"basic")
            path = OUT / f"nested_all_p{p}_s{s}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as checkpoint:
                    assert checkpoint["code_sha256"].item()==code_hash and checkpoint["input_hashes"].item()==json.dumps(hashes)
                    assert np.array_equal(checkpoint["fold"],fold) and np.array_equal(checkpoint["score"],frozen)
                    nested = checkpoint["nested"]
                mode = "validated checkpoint"
            else:
                if p==0 and s==0:
                    nested,inner,inner_sim,coef = first_run(fold,frozen,sims,original,y)
                    mode = "original single-run item files"
                else:
                    nested,inner,inner_sim,coef = fit_inner(fold,y,groups,frozen,similarities,sims,fp,maccs,descriptors,seed)
                    mode = "10 fresh inner models"
                assert np.isfinite(nested).all()
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, partition=p, model_seed=seed, fold=fold, reference=y, source_rows=source_rows,
                              score=frozen, similarity=sims, original=original, nested=nested, inner_score=inner,
                              inner_similarity=inner_sim, ranker_intercept_and_coefficients=coef,
                              code_sha256=code_hash, input_hashes=json.dumps(hashes))
                tmp.replace(path)
            rows, items, clusters = check_and_summarize(p,s,fold,frozen,sims,original,nested,groups,y,historical)
            items.insert(4,"source_row",source_rows)
            all_rows += rows
            all_items.append(items)
            for k,v in clusters.items():
                all_clusters.setdefault(k,[]).append(v)
            progress.append(dict(partition=p,seed_index=s,model_seed=seed,source=mode,seconds=round(time.monotonic()-start,2),
                                 pooled={v["policy"]:v["balanced_error_pct"] for v in rows if v["allocation"]=="pooled"}))
            write_json(progress_path, {"completed":len(progress),"total":15,"runs":progress})
            print(f"Finished {len(progress)}/15 P{p} seed {seed}: {progress[-1]['seconds']} s", flush=True)
    run_table = pd.DataFrame(all_rows)
    run_table.to_csv(OUT/"nested_all_runs.csv",index=False,float_format="%.17g")
    pd.concat(all_items,ignore_index=True).to_csv(OUT/"nested_all_item_scores.csv.gz",index=False,float_format="%.17g")
    allocation = aggregate(y,groups,run_table,all_clusters)
    checks = pd.read_csv(SOURCE / "replay/paired_contrasts.csv")
    for short,right in (("uniform","random1"),("nearest","near1")):
        row = checks[(checks.left=="basic1")&(checks.left_pct==10)&(checks.right==right)&(checks.right_pct==10)].iloc[0]
        d = allocation["pooled"]["differences"]["basic_original_minus_"+short]
        assert np.allclose([d["difference_pp"],*d["conditional_95_ci_pp"]],[row.delta_pp,row.lo_pp,row.hi_pp],rtol=0,atol=1e-7)
    write_json(OUT/"nested_all_summary.json", {
        "design":"Post hoc nested sensitivity across the original five development partitions and three model seeds; no held-out reevaluation.",
        "run_count":15, "outer_folds_per_run":5, "inner_folds_per_outer":4, "distinct_inner_models_per_run":10,
        "reused_initial_run":"P0 seed 20261126 was imported from nested_item_scores.csv and nested_inner_oof.csv.",
        "model_seeds":SEEDS, "outer_scores":"Unchanged archived first draw for the corresponding partition and model seed.",
        "inner_training":"Each network uses the three folds remaining after excluding the outer and inner folds. Descriptor standardisation, class weights, similarity and fitting use only those three folds. Each outer ranker uses inner OOF rows from the four other folds.",
        "inner_seeds":"For excluded a<b (0-based), training seed = model_seed+100*(a+1)+b+1. First-dropout seed for the inner scoring fold k = model_seed+10000+100*(a+1)+10*(b+1)+k. Architecture and optimiser are inherited from train_models.py.",
        "quota":163, "allocation_methods":"Pooled uses whole-batch top 163, as in the original replay. Fold-local distributes 163 slots by largest remainder, breaking ties by ascending fold ID, then ranks independently inside each outer fold.",
        "fold_local_quotas_by_partition":[quota_vector(f).tolist() for f in folds],
        "interval":"Same 1,000 paired family resamples as the original replay. Each family carries its predictions, checks and both error counts from all 15 runs together. Fixed fits and lists; no partition or seed resampling.",
        "inputs_sha256":hashes, "versions":{"torch":str(torch.__version__),"numpy":np.__version__,
                              "sklearn":single.sklearn.__version__,"rdkit":single.rdkit.__version__},
        "torch_cpu_threads":torch.get_num_threads(), "allocation":allocation})
    print("15-run archived contrasts and intervals reproduced; item-level and summary files ready.",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
