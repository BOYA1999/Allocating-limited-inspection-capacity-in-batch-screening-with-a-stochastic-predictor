"""Retrospective independent-batch replay for PubChem AID 624339."""
import hashlib
import importlib
import json
import os
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "2"

import torch
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

holdout = importlib.import_module("analyze_holdout")
archive = holdout.archive
fingerprint = importlib.import_module("make_features").fp_bits
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "pubchem_AID624339.csv"
OUTPUT = ROOT / "results" / "external_pampa"
RDLogger.DisableLog("rdApp.*")


def structure_keys(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Cannot parse deposited structure {smiles}")
    parent = rdMolStandardize.ChargeParent(molecule)
    return (Chem.MolToInchiKey(molecule), Chem.MolToInchiKey(parent).split("-")[0],
            MurckoScaffold.MurckoScaffoldSmiles(mol=parent, includeChirality=False))


def label(value, qualifier):
    if pd.isna(value):
        return None
    if qualifier in ("", "="):
        return int(value > 10)
    if qualifier == "<" and value <= 10:
        return 0
    if qualifier == ">" and value >= 10:
        return 1
    return None


def prepare(frame):
    raw = pd.read_csv(RAW, dtype=str, keep_default_na=False)
    ext = raw.loc[raw.PUBCHEM_RESULT_TAG.str.isnumeric()].copy()
    ext = ext.rename(columns={"PUBCHEM_RESULT_TAG": "tag", "PUBCHEM_CID": "cid",
                              "PUBCHEM_EXT_DATASOURCE_SMILES": "smiles", "PAMPA": "permeability",
                              "20% ACN added": "acn", "PAMPA_Qualifier": "qualifier",
                              "PUBCHEM_ACTIVITY_OUTCOME": "deposited_outcome"})
    ext = ext[["tag", "cid", "smiles", "permeability", "qualifier", "acn", "deposited_outcome"]]
    ext = ext.astype({"tag": int, "cid": int, "permeability": float}).sort_values("tag")
    ext["label"] = [label(x, q) for x, q in zip(ext.permeability, ext.qualifier)]
    ext[["full_key", "parent_connectivity", "family"]] = list(map(structure_keys, ext.smiles))
    main_keys = pd.DataFrame(list(map(structure_keys, frame.Drug)),
                             columns=["full_key", "parent_connectivity", "family"])
    ext["shared_cid"] = ext.cid.isin(frame.Drug_ID)
    for key in main_keys:
        ext["shared_" + key] = ext[key].isin(main_keys[key])
    shared_dev_families = set(main_keys.loc[frame.split == "dev", "family"])
    ext["family_in_development"] = ext.family.isin(shared_dev_families)
    overlap = ext[["shared_cid", "shared_full_key", "shared_parent_connectivity"]].any(axis=1)
    ok = ~overlap & ext.label.notna()
    # Select the first eligible deposited record separately in each cohort.
    eligible = ext.loc[ok & (ext.acn == "")].drop_duplicates("parent_connectivity")
    ext["primary"] = ext.tag.isin(eligible.tag)
    eligible = ext.loc[ok].drop_duplicates("parent_connectivity")
    ext["all_solvents"] = ext.tag.isin(eligible.tag)
    return ext


def score(dev, items):
    result = ROOT / "results"
    train_fp = np.load(result / "pilot_X.npy")[np.load(result / "pilot_dev_index.npy")]
    ext_fp = np.stack([fingerprint(s) for s in items.smiles])
    d_train = np.array([archive.desc(s) for s in dev.Drug], dtype=np.float32)
    mu, sd = d_train.mean(0), d_train.std(0) + 1e-6

    def combine(fp, smiles, d):
        keys = np.stack([archive.maccs(s) for s in smiles])
        return np.hstack([fp, keys, (d - mu) / sd]).astype(np.float32)

    x_train = combine(train_fp, dev.Drug, d_train)
    x_ext = combine(ext_fp, items.smiles, np.array([archive.desc(s) for s in items.smiles], dtype=np.float32))
    y_train = dev.Y.to_numpy(dtype=np.float32)
    seed = archive.SEEDS[0]
    model = archive.train(x_train, y_train, seed)
    model.train()
    torch.manual_seed(seed + 5000)
    with torch.no_grad():
        forecast = torch.sigmoid(model(torch.from_numpy(x_ext))).numpy()
    intersection = ext_fp.astype(np.float32) @ train_fp.astype(np.float32).T
    union = ext_fp.sum(1)[:, None] + train_fp.sum(1)[None, :] - intersection
    sim = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0).max(1)
    oof = np.load(result / "formal_draws.npy", mmap_mode="r")[0, 0, :, 0]
    s_dev = np.load(result / "pilot_simmax.npy")
    risk = holdout.rank_risk(oof, forecast, y_train, s_dev, sim)
    return forecast, sim, risk


def evaluate(name, items):
    items = items.sort_values("tag").copy()
    truth = items.label.to_numpy(dtype=bool)
    prediction = items.probability.to_numpy() >= 0.5
    n, positive, negative = len(items), int(truth.sum()), int((~truth).sum())
    if not positive or not negative:
        raise ValueError("Balanced error is undefined because a class is absent")
    q = round(0.1 * n)
    masks = {"direct": np.zeros(n), "uniform": np.full(n, q / n)}
    for key, rank in (("nearest", np.abs(items.probability - 0.5)), ("basic", -items.basic_risk)):
        picked = np.zeros(n)
        picked[np.argsort(rank.to_numpy(), kind="stable")[:q]] = 1
        masks[key] = picked
        items[key + "_checked"] = picked.astype(int)
    weights = holdout.bootstrap_weights(items.family)
    bp, bn = weights @ truth, weights @ (~truth)
    keep = (bp > 0) & (bn > 0)
    boot, points, rows = {}, {}, []
    for key, mask in masks.items():
        fn = (truth & ~prediction) * (1 - mask)
        fp = (~truth & prediction) * (1 - mask)
        points[key] = 50 * (fn.sum() / positive + fp.sum() / negative)
        boot[key] = 50 * ((weights[keep] @ fn) / bp[keep] + (weights[keep] @ fp) / bn[keep])
        rows.append({"cohort": name, "n": n, "pass": positive, "fail": negative, "rule": key,
                     "checks": 0 if key == "direct" else q, "false_rejects": fn.sum(),
                     "false_releases": fp.sum(), "balanced_error_pct": points[key]})
    contrasts = []
    for first, second in (("basic", "uniform"), ("nearest", "uniform"),
                          ("basic", "nearest"), ("basic", "direct")):
        lo, hi = np.percentile(boot[first] - boot[second], [2.5, 97.5])
        contrasts.append({"cohort": name, "first": first, "second": second,
                          "delta_pp": points[first] - points[second], "lo_pp": lo, "hi_pp": hi})
    report = {"families": items.family.nunique(), "shared_families_with_development":
              items.loc[items.family_in_development, "family"].nunique(),
              "rows_sharing_development_family": int(items.family_in_development.sum()),
              "valid_bootstrap": int(keep.sum()), "total_bootstrap": len(keep),
              "shared_checks": int((masks["nearest"] * masks["basic"]).sum()),
              "pp_per_false_release": 50 / negative, "pp_per_false_reject": 50 / positive}
    items["cohort"] = name
    return rows, contrasts, report, items


def main():
    OUTPUT.mkdir(exist_ok=True)
    frame = pd.read_csv(ROOT / "results" / "split_pampa.csv")
    main_source = pd.read_csv(ROOT / "data" / "raw" / "pampa_ncats.tab", sep="\t")
    assert frame.Drug.tolist() == main_source.Drug.tolist()
    ext = prepare(frame)
    ext.to_csv(OUTPUT / "eligibility.csv", index=False)
    kept = ext.loc[ext.primary | ext.all_solvents].sort_values(["primary", "tag"], ascending=[False, True]).copy()
    forecast, sim, risk = score(frame.loc[frame.split == "dev"], kept)
    kept["probability"], kept["nearest_similarity"], kept["basic_risk"] = forecast, sim, risk
    rows, comparisons, scored = [], [], []
    report = {"source_url": "https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/624339/CSV",
              "sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(), "rows": len(ext),
              "solvent_flagged": int((ext.acn != "").sum()), "unresolved": int(ext.label.isna().sum()),
              "exact_cutoff": int(((ext.qualifier == "") & (ext.permeability == 10)).sum()),
              "full_key_overlaps": int(ext.shared_full_key.sum()), "cid_overlaps": int(ext.shared_cid.sum()),
              "parent_connectivity_overlaps": int(ext.shared_parent_connectivity.sum()),
              "ext_parent_unique": ext.parent_connectivity.nunique(),
              "deposited_vs_reconstructed_disagreements_among_resolved": int(
                  (ext.loc[ext.label.notna(), "label"] !=
                   (ext.loc[ext.label.notna(), "deposited_outcome"] == "Active")).sum()),
              "software": holdout.software_environment()}
    for name in ("primary", "all_solvents"):
        counts, diffs, table, items = evaluate(name, kept.loc[kept[name]])
        rows.extend(counts)
        comparisons.extend(diffs)
        report[name] = table
        scored.append(items)
    pd.concat(scored, ignore_index=True).to_csv(OUTPUT / "scored_items.csv", index=False)
    pd.DataFrame(rows).to_csv(OUTPUT / "policies.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUTPUT / "contrasts.csv", index=False)
    (OUTPUT / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    main()
