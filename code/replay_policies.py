"""Corrected batch inspection replay from frozen development predictions.

Run from any working directory. The held-out input is the previously saved
count summary only. Historical outputs are retained for comparison.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results"
OUT = SOURCE / "replay"
SEED = 20261126
MAIN = 10
QUOTAS = range(0, 21)
REPEATS = (1, 2, 4, 8)


def write_csv(rows, name):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, float_format="%.10g")


def nearest_training_similarity(fingerprints, folds):
    bits = fingerprints.astype(np.float32)
    intersection = bits @ bits.T
    totals = bits.sum(1)
    union = totals[:, None] + totals[None, :] - intersection
    sim = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    scores = np.empty_like(folds, dtype=np.float32)
    for p, fold in enumerate(folds):
        for k in np.unique(fold):
            held = fold == k
            scores[p, held] = sim[np.ix_(held, ~held)].max(1)
    return scores


def observer(mean, spread, sim, fold, y, t, variant):
    margin = np.abs(mean - 0.5)
    cols = [margin, sim, np.full(len(y), t)]
    if variant in ("mean", "full"):
        cols.append(mean)
    if variant in ("sd", "full"):
        cols.append(spread)
    X = np.column_stack(cols)
    error = (mean >= 0.5) != y
    risk = np.empty(len(y))
    penalty = np.empty(len(y))
    for k in np.unique(fold):
        held = fold == k
        classifier = LogisticRegression(C=1.0, max_iter=3000)
        classifier.fit(X[~held], error[~held])
        risk[held] = classifier.predict_proba(X[held])[:, 1]
        prevalence = np.mean(y[~held])
        penalty[held] = np.where(mean[held] >= .5, 1 / (1 - prevalence), 1 / prevalence)
    return risk, risk * penalty


def adaptive_plan(means, risks, q):
    """Reproduce the recorded queue and charge only prefixes needed by its rule."""
    n = len(risks[1])
    stage = np.ones(n, dtype=int)
    last_risk = risks[1].copy()
    low, high = np.quantile(risks[1], [.60, .90])
    queued = risks[1] >= high
    middle = (risks[1] > low) & ~queued
    # In this dataset both second- and fourth-stage populations always exceed 10.
    assert middle.sum() >= 10
    stage[middle] = 2
    last_risk[middle] = risks[2][middle]
    low, high = np.quantile(risks[2][middle], [.60, .90])
    queued |= middle & (risks[2] >= high)
    middle &= (risks[2] > low) & (risks[2] < high)
    assert middle.sum() >= 10
    stage[middle] = 4
    last_risk[middle] = risks[4][middle]
    queued |= middle & (risks[4] > np.quantile(risks[4][middle], .60))
    queue = np.flatnonzero(queued)
    selected = queue[np.argsort(-last_risk[queue], kind="stable")[:q]]
    checked = np.zeros(n, dtype=bool)
    checked[selected] = True
    # The historical rule falls back to a four-draw decision for overflow.
    stage[queued & ~checked] = 4
    decision = np.choose(np.searchsorted([1, 2, 4], stage),
                         [means[k] >= .5 for k in (1, 2, 4)])
    billed = np.where(checked, 4, stage)
    return decision, checked, stage, billed


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = np.load(SOURCE / "formal_partitions.npz")
    folds, y, group = frozen["folds"], frozen["y"].astype(bool), frozen["scaffold"]
    n = len(y)
    npos, nneg = int(y.sum()), int((~y).sum())
    dev_rows = np.load(SOURCE / "pilot_dev_index.npy")
    fp = np.load(SOURCE / "pilot_X.npy", mmap_mode="r")[dev_rows]
    meta = pd.read_csv(SOURCE / "pilot_meta.csv", usecols=["split", "scaffold"], keep_default_na=False)
    assert np.array_equal(np.flatnonzero(meta.split == "dev"), dev_rows)
    assert np.array_equal(meta.scaffold.to_numpy()[dev_rows], group)
    assert set(group).isdisjoint(set(meta.scaffold[meta.split == "test"]))
    for fold in folds:
        assert pd.DataFrame({"group": group, "fold": fold}).groupby("group").fold.nunique().max() == 1
    draws = np.load(SOURCE / "formal_draws.npy")
    forests = np.load(SOURCE / "formal_rf.npy")
    assert draws.shape == (5, 3, n, 8)
    similarity = nearest_training_similarity(fp, folds)
    old_sim = np.load(SOURCE / "pilot_simmax.npy")
    assert np.allclose(similarity[0], old_sim, rtol=0, atol=1e-7)
    sim_changes = np.sum(np.abs(similarity - old_sim) > 1e-7, axis=1)
    quant = {pct: round(n * pct / 100) for pct in QUOTAS}
    _, gid = np.unique(group, return_inverse=True)
    G = int(gid.max() + 1)
    group_pos = np.bincount(gid, weights=y, minlength=G)
    group_neg = np.bincount(gid, weights=~y, minlength=G)
    rows, ablation, repeats, random_rows, forest_rows = [], [], [], [], []
    audit_rows, calibration, panels = [], [], []
    clusters = {}
    row_info = {}

    def evaluate(p, s, name, pct, decision, checked, calls, billed=None, model="net"):
        # A fractional selection vector is the exact expectation for uniform sampling.
        fraction = np.asarray(checked, dtype=float)
        rejected = (y & ~decision).astype(float)
        accepted = (~y & decision).astype(float)
        residual_fn = rejected * (1 - fraction)
        residual_fp = accepted * (1 - fraction)
        fn, fa = residual_fn.sum(), residual_fp.sum()
        checked_pos, checked_neg = (fraction * y).sum(), (fraction * ~y).sum()
        fix_fn, fix_fp = (rejected * fraction).sum(), (accepted * fraction).sum()
        r = .5 * (fn / npos + fa / nneg)
        row = dict(partition=p, seed=s, policy=name, quota_pct=pct, slots=quant[pct],
                   checked=fraction.sum(), calls=float(np.mean(calls)),
                   legacy_charge=float(np.mean(billed)) if billed is not None else float(np.mean(calls)),
                   fn=fn, fp=fa, checked_pos=checked_pos, checked_neg=checked_neg,
                   fix_fn=fix_fn, fix_fp=fix_fp, loss=r, frr=fn/npos, far=fa/nneg)
        if model == "forest":
            forest_rows.append(row)
            return
        rows.append(row)
        if pct in (0, 5, 10, 20):
            key = (name, pct)
            cluster_fn = np.bincount(gid, weights=residual_fn, minlength=G)
            cluster_fp = np.bincount(gid, weights=residual_fp, minlength=G)
            clusters.setdefault(key, []).append([cluster_fn, cluster_fp])
            row_info.setdefault(key, []).append(r)

    def ordered(scores, count):
        chosen = np.zeros(n, dtype=bool)
        chosen[np.argsort(-scores, kind="stable")[:count]] = True
        return chosen

    for p, fold in enumerate(folds):
        for s in range(3):
            sequence = draws[p, s]
            means = {t: sequence[:, :t].mean(1) for t in REPEATS}
            margin = {t: np.abs(means[t] - .5) for t in REPEATS}
            sd = {t: sequence[:, :t].std(1, ddof=1) if t > 1 else np.zeros(n) for t in REPEATS}
            d = {t: means[t] >= .5 for t in REPEATS}
            risks = {}
            for t in (1, 2, 4):
                for variant in ("basic", "mean", "sd", "full"):
                    score, weighted = observer(means[t], sd[t], similarity[p], fold, y, t, variant)
                    risks[t, variant] = score
                    if variant == "full":
                        risks[t, "weighted"] = weighted
                    ablation.append(dict(partition=p, seed=s, draws=t, variant=variant,
                                         auc=roc_auc_score(d[t] != y, score),
                                         brier=brier_score_loss(d[t] != y, score)))
            for t in REPEATS:
                evaluate(p, s, f"direct{t}", 0, d[t], np.zeros(n), t)
                was_wrong, now_wrong = d[1] != y, d[t] != y
                repeats.append(dict(partition=p, seed=s, draws=t, auc=roc_auc_score(y, means[t]),
                                    brier=brier_score_loss(y, means[t]), flips=(d[1] != d[t]).sum(),
                                    fixed=(was_wrong & ~now_wrong).sum(), introduced=(~was_wrong & now_wrong).sum(),
                                    median_sd=np.median(sd[t]), correlation=np.corrcoef(margin[t], sd[t])[0,1] if t > 1 else np.nan))
                if t in (1, 8):
                    bins = np.minimum((means[t] * 10).astype(int), 9)
                    for j in np.unique(bins):
                        part = bins == j
                        calibration.append(dict(partition=p, seed=s, draws=t, score_bin=int(j),
                                                count=int(part.sum()), score_sum=float(means[t][part].sum()),
                                                positive=int(y[part].sum())))
            rankings = dict(near1=(1, -margin[1]), near4=(4, -margin[4]),
                            basic1=(1, risks[1, "basic"]), basic4=(4, risks[4, "basic"]),
                            full1=(1, risks[1, "full"]), weighted1=(1, risks[1, "weighted"]))
            for pct in QUOTAS:
                q = quant[pct]
                for name, (t, score) in rankings.items():
                    chosen = ordered(score, q)
                    assert chosen.sum() == q
                    if name.startswith("near") and 0 < q < n:
                        assert margin[t][chosen].max() <= margin[t][~chosen].min()
                    evaluate(p, s, name, pct, d[t], chosen, t)
                for t in (1, 4):
                    evaluate(p, s, f"random{t}", pct, d[t], np.full(n, q/n), t)
                if pct in (5, 10, 20):
                    for variant in ("full", "basic"):
                        decision, checked, used, billed = adaptive_plan(means, {t: risks[t, variant] for t in (1,2,4)}, q)
                        evaluate(p, s, "adaptive_" + variant, pct, decision, checked, used, billed)
            for t in (1, 4):
                rng = np.random.default_rng(SEED + 100*p + s)
                q = quant[MAIN]
                raw = np.mean((y & ~d[t])) * n/npos/2 + np.mean((~y & d[t])) * n/nneg/2
                w = np.where(y, .5/npos, .5/nneg) * (d[t] != y)
                values = [raw - w[rng.choice(n, q, replace=False)].sum() for _ in range(300)]
                random_rows.append(dict(partition=p, seed=s, draws=t, mean=np.mean(values),
                                        lo=np.quantile(values,.025), hi=np.quantile(values,.975),
                                        exact=raw*(1-q/n)))
            old_score, _ = observer(means[1], sd[1], old_sim, fold, y, 1, "basic")
            def archive_loss(decision, ix):
                adj=decision.copy()
                adj[ix]=y[ix]
                return .5*((y & ~adj).sum()/npos + (~y & adj).sum()/nneg)
            q = quant[MAIN]
            far_idx = np.argsort(-margin[4])[:q]
            old_idx = np.argsort(-old_score)[:q]
            audit_rows.append(dict(partition=p, seed=s, old_basic=archive_loss(d[1],old_idx),
                                   old_far4=archive_loss(d[4],far_idx), changed_context=int(sim_changes[p]),
                                   common_near_basic=int((ordered(-margin[1],q) & ordered(risks[1,"basic"],q)).sum())))
            if p==0 and s==0:
                panels = pd.DataFrame({"margin4":margin[4], "sd4":sd[4], "sim0":similarity[0],
                                       "mean4":means[4],"reference":y.astype(int)})
        mr = forests[p]
        dd = mr >= .5
        base_risk, _ = observer(mr, np.zeros(n), similarity[p], fold, y, 1, "basic")
        for name, checking in [
                ("direct", np.zeros(n)), ("random", np.full(n, quant[MAIN]/n)),
                ("near", ordered(-np.abs(mr-.5), quant[MAIN])),
                ("basic", ordered(base_risk, quant[MAIN]))]:
            evaluate(p, 0, name, 0 if name=="direct" else MAIN, dd, checking, 1, model="forest")

    # Paired intervals resample groups, keeping all runs and allocation weights together.
    rng = np.random.default_rng(SEED)
    boot = np.stack([np.bincount(rng.integers(G, size=G), minlength=G) for _ in range(1000)])
    dp, dn = boot @ group_pos, boot @ group_neg
    assert dp.min() > 0 and dn.min() > 0
    boot_loss = {}
    for key, vectors in clusters.items():
        efn, efp = np.asarray(vectors).mean(axis=0)
        boot_loss[key] = .5*((boot @ efn)/dp + (boot @ efp)/dn)
    contrasts = []
    def paired(left, right):
        a = np.asarray(row_info[left])-np.asarray(row_info[right])
        lo, hi = np.quantile(100*(boot_loss[left]-boot_loss[right]), [.025,.975])
        contrasts.append(dict(left=left[0], left_pct=left[1], right=right[0], right_pct=right[1],
                              delta_pp=100*a.mean(), lo_pp=lo, hi_pp=hi, wins=int((a<0).sum()), runs=len(a)))
    for pct in (5,10,20):
        for policy in ("basic1","basic4","near1","near4","random1","random4","full1","weighted1"):
            paired((policy,pct), ("direct1",0))
        paired(("basic1",pct),("near4",pct))
        paired(("basic1",pct),("near1",pct))
        paired(("basic1",pct),("random4",pct))
        paired(("basic1",pct),("random1",pct))
        paired(("basic1",pct),("full1",pct))
        paired(("basic4",pct),("near4",pct))
    for t in (2,4,8):
        paired((f"direct{t}",0),("direct1",0))
    for policy in ("near4","basic4","adaptive_full","adaptive_basic","weighted1"):
        paired((policy,10),("basic1",10))
    paired(("near4",10),("near1",10))
    paired(("weighted1",10),("near1",10))

    archive = json.loads((SOURCE/"formal_analysis.json").read_text(encoding="utf-8"))
    audit = pd.DataFrame(audit_rows)
    for col, key in [("old_basic","S4_M0_t1@0.10"), ("old_far4","S3_boundary@0.10")]:
        assert abs(audit[col].mean()-archive["summary"][key]["mean_R"]) < .00006
    hold = json.loads((SOURCE/"formal_test.json").read_text(encoding="utf-8"))
    a, b, qs = hold["test_pos"], hold["test_neg"], hold["Q"]
    loss_test = {key:.5*(hold[key]["FN"]/a+hold[key]["FP"]/b) for key in ("S0","S4")}
    test_random = (1-qs/(a+b))*loss_test["S0"]
    summary = dict(n=n, positive=npos, negative=nneg, groups=G, changed_similarity=sim_changes.tolist(),
                   folds=[len(np.unique(x)) for x in folds], bootstrap=1000, random_allocations=300,
                   test=dict(positive=a,negative=b,quota=qs,fn0=hold["S0"]["FN"],fp0=hold["S0"]["FP"],
                             fn4=hold["S4"]["FN"],fp4=hold["S4"]["FP"],direct=loss_test["S0"],
                             basic=loss_test["S4"],delta_pp=100*(loss_test["S4"]-loss_test["S0"]),
                             bootstrap_mean_pp=100*hold["delta"]["mean"], ci_pp=[100*v for v in hold["delta"]["ci95"]],
                             uniform_expected=test_random, delta_uniform_pp=100*(loss_test["S4"]-test_random)))
    write_csv(rows,"policy_runs")
    write_csv(contrasts,"paired_contrasts")
    write_csv(ablation,"observer_ablation")
    write_csv(repeats,"repetition")
    write_csv(random_rows,"random_allocation")
    write_csv(forest_rows,"forest_check")
    write_csv(audit_rows,"historical_reproduction")
    write_csv(calibration,"calibration_bins")
    write_csv(panels,"illustrative_run")
    (OUT/"accounting.json").write_text(json.dumps(summary, indent=2),encoding="utf-8")
    print(pd.DataFrame(rows).query("quota_pct==10").groupby("policy")[["loss","fn","fp","fix_fn","fix_fp","checked","calls"]].mean().round(4))
    print(pd.DataFrame(contrasts).query("left_pct==10 and (left=='basic1' or right=='basic1')").round(3).to_string(index=False))
    print(json.dumps(summary))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
