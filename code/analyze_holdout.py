"""Rebuild archived held-out scores and compare routing on fixed test items."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

# Load the torch DLLs before NumPy on Windows.
import torch
import numpy as np
import pandas as pd
import rdkit
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "validation"
SOURCE = ROOT / "code/confirm_holdout.py"
spec = importlib.util.spec_from_file_location("archive_test", SOURCE)
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)
# The imported module performs no numerical work before this override.
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
Q = 41
SEED = 20261126
B = 2000


def software_environment():
    return {"python": sys.version, "platform": platform.platform(), "torch": str(torch.__version__),
            "threads": torch.get_num_threads(), "interop": torch.get_num_interop_threads(),
            "device": "cpu", "scikit_learn": sklearn.__version__, "numpy": np.__version__,
            "rdkit": rdkit.__version__, "pandas": pd.__version__}


def generate(frame, dev):
    fingerprints = np.load(RESULTS / "pilot_X.npy")
    assert np.array_equal(np.flatnonzero(dev), np.load(RESULTS / "pilot_dev_index.npy"))
    y = frame.loc[dev, "Y"].to_numpy(dtype=np.float32)
    descriptors = np.asarray([archive.desc(s) for s in frame.Drug], dtype=np.float32)
    keys = np.stack([archive.maccs(s) for s in frame.Drug])
    mu, sd = descriptors[dev].mean(0), descriptors[dev].std(0) + 1e-6
    features = np.hstack((fingerprints, keys, (descriptors - mu) / sd)).astype(np.float32)
    xt = torch.from_numpy(features[~dev])
    draws = np.empty((len(archive.SEEDS), len(xt), archive.N_DRAWS), dtype=np.float32)
    for i, seed in enumerate(archive.SEEDS):
        print(f"Training full-development seed {seed}", flush=True)
        model = archive.train(features[dev], y, seed)
        torch.manual_seed(seed + 5000)
        model.train()
        with torch.no_grad():
            for t in range(archive.N_DRAWS):
                draws[i, :, t] = torch.sigmoid(model(xt)).numpy()
    np.savez_compressed(OUT/"holdout_draws.npz", probabilities=draws, row_index=np.flatnonzero(~dev),
                        model_seeds=archive.SEEDS,
                        training_environment=json.dumps(software_environment(), sort_keys=True))
    return draws


def rank_risk(dev_score, test_score, dev_y, sim_dev, sim_test):
    wrong = (dev_score >= 0.5) != dev_y
    estimator = LogisticRegression(max_iter=3000, C=1.0)
    estimator.fit(np.column_stack((np.abs(dev_score - 0.5), sim_dev)), wrong)
    return estimator.predict_proba(np.column_stack((np.abs(test_score - 0.5), sim_test)))[:, 1]


def bootstrap_weights(families):
    group, unique = pd.factorize(families, sort=False)
    rng = np.random.default_rng(SEED)
    counts = np.zeros((B, len(unique)), dtype=np.int16)
    for b in range(B):
        chosen = rng.choice(len(unique), size=len(unique), replace=True)
        counts[b] = np.bincount(chosen, minlength=len(unique))
    return counts[:, group]


def summarize(mode, y, decisions, weights, rows, contrasts):
    positive, negative = int(y.sum()), int((~y).sum())
    bp, bn = weights @ y, weights @ (~y)
    assert min(bp.min(), bn.min()) > 0
    points, boot = {}, {}
    for name in ("direct", "uniform", "nearest", "basic"):
        decision = decisions["direct" if name == "uniform" else name]
        factor = 1 - Q / len(y) if name == "uniform" else 1.0
        fn, fp = y & ~decision, ~y & decision
        nfn, nfp = factor * fn.sum(), factor * fp.sum()
        points[name] = 50 * (nfn/positive + nfp/negative)
        boot[name] = 50 * factor * ((weights @ fn) / bp + (weights @ fp) / bn)
        lo, hi = np.percentile(boot[name], [2.5, 97.5])
        rows.append(dict(mode=mode, rule=name, checks=0 if name=="direct" else Q,
                         false_rejects=nfn, false_accepts=nfp, balanced_error_pct=points[name],
                         lo_pct=lo, hi_pct=hi))
    for name, cmp in (("basic","direct"), ("basic","uniform"), ("nearest","uniform"),
                      ("basic","nearest"), ("nearest","direct"), ("uniform","direct")):
        diffs = boot[name] - boot[cmp]
        lo, hi = np.percentile(diffs, [2.5,97.5])
        contrasts.append(dict(mode=mode, rule=name, comparator=cmp, delta_pp=points[name]-points[cmp],
                              lo_pp=lo, hi_pp=hi, bootstrap_mean_pp=diffs.mean()))


def analyze(frame, dev, draws):
    item = frame.loc[~dev, ["Drug_ID", "Y", "scaffold"]].reset_index(names="row_index")
    truth = item.Y.to_numpy(dtype=bool)
    dev_y = frame.loc[dev, "Y"].to_numpy(dtype=bool)
    assert len(item)==407 and truth.sum()==348 and item.scaffold.nunique()==233
    fp = np.load(RESULTS/"pilot_X.npy").astype(np.float32)
    overlap = fp[~dev] @ fp[dev].T
    union = fp[~dev].sum(1)[:,None] + fp[dev].sum(1)[None,:] - overlap
    sim_test = np.divide(overlap, union, out=np.zeros_like(overlap), where=union>0).max(1)
    sim_dev = np.load(RESULTS/"pilot_simmax.npy")
    assert np.array_equal(np.load(RESULTS/"formal_partitions.npz")["y"], dev_y)
    oof = np.load(RESULTS/"formal_draws.npy", mmap_mode="r")[0]
    historical = oof[0,:,0]
    ensemble = draws.mean(axis=(0,2))
    modes = [("archived_single", draws[0,:,0], historical)]
    for i, seed in enumerate(archive.SEEDS):
        modes.append((f"seed{seed}_8", draws[i].mean(axis=1), historical))
    modes.extend([("ensemble24_protocol", ensemble, historical),
                  ("ensemble24_score_matched", ensemble, oof.mean(axis=(0,2)))])
    weights = bootstrap_weights(item.scaffold)
    rows, contrasts = [], []
    item["similarity_full_dev"] = sim_test
    for name, score, calibration in modes:
        risk = rank_risk(calibration, score, dev_y, sim_dev, sim_test)
        decisions = {"direct":score>=0.5}
        item[name+"_score"], item[name+"_risk"] = score, risk
        for rule, order in (("nearest",np.argsort(np.abs(score-0.5))), ("basic",np.argsort(-risk))):
            checked = np.zeros(len(item),dtype=bool)
            checked[order[:Q]] = True
            decisions[rule] = np.where(checked, truth, decisions["direct"])
            item[name+"_"+rule] = checked.astype(int)
        summarize(name, truth, decisions, weights, rows, contrasts)
    pol = pd.DataFrame(rows)
    dif = pd.DataFrame(contrasts)
    archived = json.loads((RESULTS/"formal_test.json").read_text(encoding="utf-8"))
    checks = {}
    for key, rule in (("S0","direct"),("S4","basic")):
        row = pol[(pol["mode"]=="archived_single") & (pol.rule==rule)].iloc[0]
        checks[rule] = {"observed":[int(row.false_rejects),int(row.false_accepts)],
                        "archive":[archived[key]["FN"],archived[key]["FP"]]}
    historical_delta = dif[(dif["mode"] == "archived_single") &
                           (dif.rule == "basic") & (dif.comparator == "direct")].iloc[0]
    reconstructed_ci = [round(historical_delta.lo_pp / 100, 4), round(historical_delta.hi_pp / 100, 4)]
    reconstructed_mean = round(historical_delta.bootstrap_mean_pp / 100, 4)
    reconstructed_auc = round(roc_auc_score(truth, draws[0].mean(axis=1)), 4)
    with np.load(OUT/"holdout_draws.npz") as saved:
        training_environment = json.loads(str(saved["training_environment"]))
    files = [SOURCE, Path(__file__).resolve(), OUT/"holdout_draws.npz"]
    files += [RESULTS/s for s in ("formal_draws.npy","formal_partitions.npz","split_pampa.csv",
                                   "pilot_simmax.npy","pilot_X.npy","pilot_dev_index.npy","formal_test.json")]
    meta = dict(archive_counts_match=all(c["observed"]==c["archive"] for c in checks.values()),
                archive_bootstrap_match=bool(reconstructed_ci == archived["delta"]["ci95"] and
                                             reconstructed_mean == archived["delta"]["mean"]),
                archive_seed0_auc_match=bool(reconstructed_auc == archived["test_auc_8draw_seed0"]),
                archive_counts_FN_FP=checks, seed_order=archive.SEEDS, draws_per_seed=archive.N_DRAWS,
                quota=Q, rows=len(item), families=item.scaffold.nunique(), development_rows=int(dev.sum()),
                modes={"archived_single":"First draw of first seed. P0 first-seed first-draw OOF risk fit.",
                       "seed*_8":"Eight draws averaged within the named seed, applying the same fixed P0 single-draw risk fit.",
                       "ensemble24_protocol":"Mean of all 24 held-out scores. Apply original P0 first-seed first-draw OOF risk fit to the pooled margin. The protocol names the development partition and seed and prescribes pooled predictions. We retained the archived draw count for fitting risk.",
                       "ensemble24_score_matched":"Same held-out mean with a new risk fit using P0 OOF margins and error indicators from the mean of three seeds and eight draws. This sensitivity analysis uses all three fitting seeds."},
                bootstrap={"replicates":B,"seed":SEED,"units":"held-out scaffold families",
                           "estimand":"Rule minus comparator (pp), conditional on fixed predictor, scores and original lists. Uniform uses exact expected residual error with original inclusion probability 41/407. All rules share sampled families. No reranking or test fitting. Percentile endpoints."},
                interpretation="Post-review analyses reuse a previously evaluated batch. Additional rules and intervals are retrospective comparisons.",
                training_environment=training_environment, software=software_environment(),
                sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    for df, stem in ((item,"items"),(pol,"policies"),(dif,"contrasts")):
        df.to_csv(OUT/f"holdout_{stem}.csv", index=False, float_format="%.12g")
    (OUT/"holdout_manifest.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(checks))
    if not all(meta[k] for k in ("archive_counts_match", "archive_bootstrap_match", "archive_seed0_auc_match")):
        raise RuntimeError("The local reconstruction did not reproduce all archived checks; inspect the manifest.")
    print(dif[dif["mode"].isin(["archived_single","ensemble24_protocol","ensemble24_score_matched"])].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-draws", action="store_true", help="Reanalyze a stored draw archive.")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(RESULTS/"split_pampa.csv", keep_default_na=False)
    dev_mask = data.split.eq("dev").to_numpy()
    with threadpool_limits(limits=2):
        if args.reuse_draws:
            with np.load(OUT/"holdout_draws.npz") as saved:
                assert np.array_equal(saved["row_index"], np.flatnonzero(~dev_mask))
                assert np.array_equal(saved["model_seeds"], archive.SEEDS)
                scores = saved["probabilities"]
        else:
            scores = generate(data, dev_mask)
        assert scores.shape == (3,407,8)
        analyze(data, dev_mask, scores)
