"""Build a frozen, scaffold-grouped split for PAMPA_NCATS.

Design (frozen at protocol time):
  - Groups: Murcko scaffold (generic, no chirality).
  - Held-out test: 20% of each class (target proportions).
  - Development pool: 80%, split into 5 scaffold-grouped folds for cross-fitting.
  - Greedy group assignment: process groups largest-first; assign each group to the
    bucket with the largest deficit relative to target class counts.
  - The single largest scaffold group is forced into the development pool.

Writes:
  results/split_pampa.csv          (Drug_ID, scaffold, split, fold)
  results/split_manifest.json      (seed, algorithm, class counts, sha256)
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

SEED = 20261126
DATA = "data/raw/pampa_ncats.tab"
OUT_CSV = "results/split_pampa.csv"
OUT_JSON = "results/split_manifest.json"


def scaffold(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    except Exception:  # noqa: BLE001
        return None


def greedy_assign(groups, targets, force_dev=None, rng=None):
    """groups: list of (scaffold, n_pos, n_neg, n_total); targets: dict bucket->(pos,neg).

    Returns dict bucket -> list of scaffold names.
    """
    buckets = {b: {"pos": 0, "neg": 0, "scaffolds": []} for b in targets}
    order = sorted(range(len(groups)), key=lambda i: (-groups[i][3], groups[i][0]))
    for idx in order:
        name, p, n, _ = groups[idx]
        if force_dev is not None and name == force_dev:
            b = "dev_fold0"
        else:
            best, best_score = None, -1e18
            for bname, (tp, tn) in targets.items():
                dpos = tp - buckets[bname]["pos"]
                dneg = tn - buckets[bname]["neg"]
                score = dpos * p + dneg * n
                # slight preference to dev folds to keep test small
                if bname.startswith("dev"):
                    score *= 1.001
                if score > best_score:
                    best, best_score = bname, score
            b = best
        buckets[b]["pos"] += p
        buckets[b]["neg"] += n
        buckets[b]["scaffolds"].append(name)
    return {b: v["scaffolds"] for b, v in buckets.items()}


def main():
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(DATA, sep="\t")
    df["scaffold"] = df["Drug"].map(scaffold)

    # group table
    g = df.groupby("scaffold").agg(
        n=("Y", "size"), n_pos=("Y", "sum")
    ).reset_index()
    g["n_neg"] = g["n"] - g["n_pos"]
    groups = [(r.scaffold, int(r.n_pos), int(r.n_neg), int(r.n)) for r in g.itertuples()]
    print("groups:", len(groups), "rows:", len(df))

    n_pos, n_neg = int(df["Y"].sum()), int(len(df) - df["Y"].sum())
    targets = {
        "test": (0.20 * n_pos, 0.20 * n_neg),
        "dev_fold0": (0.16 * n_pos, 0.16 * n_neg),
        "dev_fold1": (0.16 * n_pos, 0.16 * n_neg),
        "dev_fold2": (0.16 * n_pos, 0.16 * n_neg),
        "dev_fold3": (0.16 * n_pos, 0.16 * n_neg),
        "dev_fold4": (0.16 * n_pos, 0.16 * n_neg),
    }
    largest = max(groups, key=lambda t: t[3])[0]
    assign = greedy_assign(groups, targets, force_dev=largest, rng=rng)

    bucket_of = {}
    for b, scafs in assign.items():
        for s in scafs:
            bucket_of[s] = b

    df["bucket"] = df["scaffold"].map(bucket_of)
    df["split"] = df["bucket"].map(lambda b: "test" if b == "test" else "dev")
    df["fold"] = df["bucket"].map(lambda b: -1 if b == "test" else int(b[-1]))

    print("\nclass counts by split:")
    print(pd.crosstab(df["split"], df["Y"]))
    print("\nclass counts by dev fold:")
    print(pd.crosstab(df["fold"], df["Y"]))
    print("\nscaffold counts by bucket:")
    print(df.groupby("bucket")["scaffold"].nunique())

    out = df[["Drug_ID", "Drug", "Y", "scaffold", "split", "fold"]].copy()
    out.to_csv(OUT_CSV, index=False)
    sha = hashlib.sha256(open(OUT_CSV, "rb").read()).hexdigest()

    manifest = {
        "seed": SEED,
        "n_rows": int(len(df)),
        "n_groups": int(len(groups)),
        "largest_group_forced_to_dev": largest,
        "class_counts": {
            "all": {"pos": n_pos, "neg": n_neg},
            "test": {"pos": int(df[df.split == "test"]["Y"].sum()),
                     "neg": int((df[df.split == "test"]["Y"] == 0).sum())},
            "dev": {"pos": int(df[df.split == "dev"]["Y"].sum()),
                    "neg": int((df[df.split == "dev"]["Y"] == 0).sum())},
        },
        "split_csv_sha256": sha,
    }
    json.dump(manifest, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nwrote", OUT_CSV, "sha256", sha[:16], "...")
    print(json.dumps(manifest["class_counts"], indent=2))


if __name__ == "__main__":
    main()
