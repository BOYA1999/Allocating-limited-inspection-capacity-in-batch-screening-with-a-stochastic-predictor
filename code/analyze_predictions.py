"""Formal analysis (Plan A): verification allocation, repetition ablation, contrasts.

Inputs:
  results/formal_draws.npy       (5 partitions, 3 seeds, 1628, 8)
  results/formal_partitions.npz  folds (5,1628), y, scaffold
Outputs:
  results/formal_analysis.json
"""
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

SEED = 20261126
QUOTAS = [0.05, 0.10, 0.20]
PRIMARY_Q = 0.10

d = np.load("results/formal_partitions.npz")
folds_all = d["folds"]
y = d["y"].astype(int)
scaf = np.array([str(s) for s in d["scaffold"]])
draws = np.load("results/formal_draws.npy")  # (5,3,n,8)
n = len(y)
n_pos, n_neg = int(y.sum()), int((1 - y).sum())
print("n", n, "pos", n_pos, "neg", n_neg)

RUNS = [(p, s) for p in range(5) for s in range(3)]
Q = {q: int(round(q * n)) for q in QUOTAS}


def mean_t(p, s, t):
    return draws[p, s, :, :t].mean(1)


def sd_t(p, s, t):
    return draws[p, s, :, :t].std(1, ddof=1) if t > 1 else np.zeros(n)


def dec(p, s, t):
    return (mean_t(p, s, t) >= 0.5).astype(int)


def feats(p, s, t, kind):
    cols = [np.abs(mean_t(p, s, t) - 0.5), SIM[(p, s)], np.full(n, t)]
    if kind in ("mean", "both"):
        cols.append(mean_t(p, s, t))
    if kind in ("sd", "both"):
        cols.append(sd_t(p, s, t))
    return np.column_stack(cols)


def crossfit(p, s, t, kind, fold):
    score = np.zeros(n)
    err = (dec(p, s, t) != y).astype(int)
    for k in range(5):
        tr, te = fold != k, fold == k
        clf = LogisticRegression(max_iter=3000, C=1.0)
        clf.fit(feats(p, s, t, kind)[tr], err[tr])
        score[te] = clf.predict_proba(feats(p, s, t, kind)[te])[:, 1]
    return score, float(roc_auc_score(err, score)), float(brier_score_loss(err, score))


def verify(dvec, score, q):
    idx = np.argsort(-score)[:q]
    out = dvec.copy()
    out[idx] = y[idx]
    return out, idx


def ber(dvec, idx=None):
    if idx is None:
        yy = y
        dd = dvec
    else:
        yy = y[idx]
        dd = dvec[idx]
    p = int((yy == 1).sum())
    q = int((yy == 0).sum())
    fn = int(((yy == 1) & (dd != 1)).sum())
    fp = int(((yy == 0) & (dd != 0)).sum())
    return 0.5 * (fn / max(p, 1) + fp / max(q, 1)), fn, fp


# similarity: reuse per-fold simmax from the frozen split (dev only)
SIM_BASE = np.load("results/pilot_simmax.npy")
SIM = {}
for p in range(5):
    for s in range(3):
        SIM[(p, s)] = SIM_BASE


def three_action(p, s, q, fold, risk1, risk2, risk4):
    q1lo, q1hi = np.quantile(risk1, [0.60, 0.90])
    dvec = np.full(n, -1)
    tfin = np.zeros(n, dtype=int)
    rfin = risk1.copy()
    queue = []
    acc = risk1 <= q1lo
    dvec[acc] = dec(p, s, 1)[acc]
    tfin[acc] = 1
    high = risk1 >= q1hi
    queue += list(np.where(high)[0])
    active = np.where((~acc) & (~high))[0]
    mid = active
    if len(active) >= 10:
        lo, hi = np.quantile(risk2[active], [0.60, 0.90])
        a2 = active[risk2[active] <= lo]
        h2 = active[risk2[active] >= hi]
        mid = active[(risk2[active] > lo) & (risk2[active] < hi)]
        dvec[a2] = dec(p, s, 2)[a2]
        tfin[a2] = 2
        rfin[active] = risk2[active]
        queue += list(h2)
    if len(mid) >= 10:
        lo4 = np.quantile(risk4[mid], 0.60)
        a4 = mid[risk4[mid] <= lo4]
        rest = mid[risk4[mid] > lo4]
        dvec[a4] = dec(p, s, 4)[a4]
        tfin[a4] = 4
        rfin[mid] = risk4[mid]
        queue += list(rest)
    else:
        dvec[mid] = dec(p, s, 2)[mid]
        tfin[mid] = 2
    queue = list(dict.fromkeys(queue))
    for rank, i in enumerate(sorted(queue, key=lambda i: -rfin[i])):
        if rank < q:
            dvec[i] = y[i]
            tfin[i] = 8
        else:
            t = tfin[i] if tfin[i] in (1, 2, 4) else 4
            dvec[i] = dec(p, s, t)[i]
            tfin[i] = t
    un = dvec < 0
    dvec[un] = dec(p, s, 1)[un]
    tfin[un] = 1
    return dvec, tfin


# ---------- per-run risk scores ----------
risk = {}
risk_auc = []
for (p, s) in RUNS:
    fold = folds_all[p]
    for t in (1, 2, 4):
        for kind in ("M0", "mean", "sd", "both"):
            sc, auc, brier = crossfit(p, s, t, kind, fold)
            risk[(p, s, t, kind)] = sc
            if kind in ("M0", "mean", "sd", "both"):
                risk_auc.append({"p": p, "s": s, "t": t, "kind": kind, "auc": auc, "brier": brier})
print("risk fits done")

# ---------- policies ----------
# decisions[(policy, q)] = list over runs
decisions = {}


def add(policy, q, p, s, dvec):
    decisions.setdefault((policy, q), {})[(p, s)] = dvec


for (p, s) in RUNS:
    add("S0", PRIMARY_Q, p, s, dec(p, s, 1))
    add("S0", 0.05, p, s, dec(p, s, 1))
    add("S0", 0.20, p, s, dec(p, s, 1))
    for t in (2, 4, 8):
        add(f"S1_T{t}", PRIMARY_Q, p, s, dec(p, s, t))
    # random verification at t=4
    for q in QUOTAS:
        rng = np.random.default_rng(SEED + 100 * p + s)
        base = dec(p, s, 4)
        rlist = []
        for _ in range(100):
            idx = rng.choice(n, Q[q], replace=False)
            dvec = base.copy()
            dvec[idx] = y[idx]
            rlist.append(ber(dvec)[0])
        decisions.setdefault(("S2_random", q), {})[(p, s)] = (
            base, np.mean(rlist), np.percentile(rlist, [2.5, 97.5]))
    # boundary / M0 / M1 at t=4 and t=1
    for q in QUOTAS:
        add("S3_boundary", q, p, s, verify(dec(p, s, 4), np.abs(mean_t(p, s, 4) - 0.5), Q[q])[0])
        add("S4_M0_t1", q, p, s, verify(dec(p, s, 1), risk[(p, s, 1, "M0")], Q[q])[0])
        add("S4b_M0_t4", q, p, s, verify(dec(p, s, 4), risk[(p, s, 4, "M0")], Q[q])[0])
        add("S5_M1_t1", q, p, s, verify(dec(p, s, 1), risk[(p, s, 1, "both")], Q[q])[0])
        d6, t6 = three_action(p, s, Q[q], folds_all[p], risk[(p, s, 1, "both")],
                              risk[(p, s, 2, "both")], risk[(p, s, 4, "both")])
        add("S6_three", q, p, s, d6)

print("policies done")

# ---------- resolve S2 (store mean R directly) ----------
policy_names = sorted({k[0] for k in decisions})
summary = {}
for (policy, q), runs in decisions.items():
    if policy == "S2_random":
        vals = [v[1] for v in runs.values()]
        lo = float(np.mean([v[2][0] for v in runs.values()]))
        hi = float(np.mean([v[2][1] for v in runs.values()]))
        summary[f"{policy}@{q:.2f}"] = {
            "mean_R": round(float(np.mean(vals)), 4),
            "sd_R": round(float(np.std(vals, ddof=1)), 4),
            "n_runs": len(vals),
            "allocation_ci95": [round(lo, 4), round(hi, 4)],
        }
        continue
    vals = [ber(v)[0] for v in runs.values()]
    fns = [ber(v)[1] for v in runs.values()]
    fps = [ber(v)[2] for v in runs.values()]
    summary[f"{policy}@{q:.2f}"] = {
        "mean_R": round(float(np.mean(vals)), 4),
        "sd_R": round(float(np.std(vals, ddof=1)), 4),
        "mean_FN": round(float(np.mean(fns)), 1),
        "mean_FP": round(float(np.mean(fps)), 1),
        "n_runs": len(vals),
    }

# ---------- cluster bootstrap by scaffold ----------
groups = pd.Series(scaf).unique()
gmap = {g: i for i, g in enumerate(groups)}
gid = np.array([gmap[s] for s in scaf])
gidx = {g: np.where(gid == i)[0] for g, i in gmap.items()}
g_pos = np.array([int((y[gidx[g]] == 1).sum()) for g in groups])
g_neg = np.array([int((y[gidx[g]] == 0).sum()) for g in groups])
# per policy/run: group sums of FN and FP
G = len(groups)
pol_keys = list(decisions.keys())
E_pos = {}
E_neg = {}
for key, runs in decisions.items():
    if key[0] == "S2_random":
        continue
    ep = np.zeros((15, G))
    en = np.zeros((15, G))
    for ri, ((p, s), dvec) in enumerate(sorted(runs.items())):
        fn = (y == 1) & (dvec != 1)
        fp = (y == 0) & (dvec != 0)
        ep[ri] = np.bincount(gid, weights=fn, minlength=G)
        en[ri] = np.bincount(gid, weights=fp, minlength=G)
    E_pos[key] = ep
    E_neg[key] = en

rng = np.random.default_rng(SEED)
n_boot = 500
boot_R = {k: np.zeros(n_boot) for k in E_pos}
for b in range(n_boot):
    gs = rng.integers(0, G, size=G)
    pos_den = g_pos[gs].sum()
    neg_den = g_neg[gs].sum()
    for key in E_pos:
        fn = E_pos[key][:, gs].sum(1)
        fp = E_neg[key][:, gs].sum(1)
        boot_R[key][b] = np.mean(0.5 * (fn / max(pos_den, 1) + fp / max(neg_den, 1)))

for key in boot_R:
    q = key[1]
    name = f"{key[0]}@{q:.2f}"
    summary[name]["ci95"] = [round(float(np.percentile(boot_R[key], 2.5)), 4),
                             round(float(np.percentile(boot_R[key], 97.5)), 4)]

# ---------- contrasts ----------
def contrast(a, b, q):
    akey = (a, q)
    bkey = (b, q)
    if akey[0] == "S2_random" or bkey[0] == "S2_random":
        return None
    per_run = []
    for (p, s) in RUNS:
        per_run.append(ber(decisions[akey][(p, s)])[0] - ber(decisions[bkey][(p, s)])[0])
    per_run = np.array(per_run)
    diffs = boot_R[akey] - boot_R[bkey]
    return {"mean": round(float(per_run.mean()), 4),
            "ci95": [round(float(np.percentile(diffs, 2.5)), 4),
                     round(float(np.percentile(diffs, 97.5)), 4)],
            "runs_negative": int((per_run < 0).sum()), "n_runs": len(per_run)}


contrasts = {}
for a, b in [("S4_M0_t1", "S0"), ("S4_M0_t1", "S3_boundary"), ("S4_M0_t1", "S5_M1_t1"),
             ("S4b_M0_t4", "S0"), ("S6_three", "S4b_M0_t4"), ("S6_three", "S4_M0_t1")]:
    contrasts[f"{a} - {b} @10%"] = contrast(a, b, PRIMARY_Q)
for q in (0.05, 0.20):
    contrasts[f"S4_M0_t1 - S0 @{q:.2f}"] = contrast("S4_M0_t1", "S0", q)
for t in (2, 4, 8):
    contrasts[f"S1_T{t} - S0 @10%"] = contrast(f"S1_T{t}", "S0", PRIMARY_Q)

# S4 vs S2 (random verification): run-level paired CI (S2 allocation variance excluded)
s4_runs = decisions[("S4_M0_t1", PRIMARY_Q)]
s2_runs = decisions[("S2_random", PRIMARY_Q)]
per_run_s2 = np.array([ber(s4_runs[k])[0] - s2_runs[k][1] for k in RUNS])
mean_s2 = float(per_run_s2.mean())
se_s2 = float(per_run_s2.std(ddof=1) / np.sqrt(len(per_run_s2)))
crit = 2.145  # t_{0.975, 14}
contrasts["S4_M0_t1 - S2_random @10%"] = {
    "mean": round(mean_s2, 4),
    "ci95": [round(mean_s2 - crit * se_s2, 4), round(mean_s2 + crit * se_s2, 4)],
    "runs_negative": int((per_run_s2 < 0).sum()), "n_runs": len(per_run_s2),
    "note": "run-level paired CI; S2 allocation variance not included (conservative for the point estimate, narrow for the CI)",
}

# ---------- risk AUC decomposition ----------
auc_tab = {}
for t in (1, 2, 4):
    auc_tab[f"t{t}"] = {}
    for kind in ("M0", "mean", "sd", "both"):
        vals = [r["auc"] for r in risk_auc if r["t"] == t and r["kind"] == kind]
        auc_tab[f"t{t}"][kind] = round(float(np.mean(vals)), 4)

out = {"n": n, "n_pos": n_pos, "n_neg": n_neg, "Q": {str(k): v for k, v in Q.items()},
       "summary": summary, "contrasts": contrasts, "risk_auc": auc_tab,
       "runs": [{"p": p, "s": s} for (p, s) in RUNS]}
json.dump(out, open("results/formal_analysis.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n== summary (10%) ==")
for k in sorted(summary):
    if k.endswith("@0.10"):
        print(k, summary[k])
print("\n== contrasts ==")
for k, v in contrasts.items():
    print(k, v)
print("\n== risk AUC ==")
print(json.dumps(auc_tab, indent=2))
print("\nwrote results/formal_analysis.json")
