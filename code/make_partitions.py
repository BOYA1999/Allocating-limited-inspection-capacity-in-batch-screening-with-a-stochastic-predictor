"""Formal experiment partitions: 5 scaffold-grouped 5-fold partitions of the dev pool.

P0 = frozen split folds (results/split_pampa.csv).
P1-P4 = greedy scaffold-grouped partitions with seeds 111/222/333/444.

Writes results/formal_partitions.npz with folds (5, n_dev) and meta.
"""
import json

import numpy as np
import pandas as pd

SEED0 = 20261126
PART_SEEDS = [111, 222, 333, 444]


def main():
    df = pd.read_csv("results/split_pampa.csv")
    dev = df[df["split"] == "dev"].reset_index(drop=True)
    dev["scaffold"] = dev["scaffold"].fillna("")
    n = len(dev)
    y = dev["Y"].to_numpy().astype(int)
    scaf = dev["scaffold"].to_numpy()
    print("dev", n, "pos", int(y.sum()), "neg", int((1 - y).sum()))

    folds = np.zeros((5, n), dtype=np.int8)
    folds[0] = dev["fold"].to_numpy()

    # groups
    g = dev.groupby("scaffold").agg(n=("Y", "size"), npos=("Y", "sum")).reset_index()
    g["nneg"] = g["n"] - g["npos"]
    groups = [(row.scaffold, int(row.npos), int(row.nneg), int(row.n)) for row in g.itertuples()]
    print("groups", len(groups), "largest", max(x[3] for x in groups))

    for pi, seed in enumerate(PART_SEEDS, start=1):
        rng = np.random.default_rng(seed)
        order = list(groups)
        rng.shuffle(order)
        order.sort(key=lambda x: -x[3])
        target = np.array([0.2 * y.sum(), 0.2 * (n - y.sum())])
        cur = np.zeros((5, 2))
        assign = {}
        for name, p, q, _ in order:
            score = (target[0] - cur[:, 0]) * p + (target[1] - cur[:, 1]) * q
            k = int(np.argmax(score))
            assign[name] = k
            cur[k] += [p, q]
        folds[pi] = np.array([assign[s] for s in scaf])
        counts = [(int(((folds[pi] == k) & (y == 1)).sum()), int(((folds[pi] == k) & (y == 0)).sum())) for k in range(5)]
        print(f"P{pi} seed {seed}: pos/neg per fold {counts}")

    np.savez_compressed("results/formal_partitions.npz", folds=folds, y=y,
                        scaffold=np.array(scaf, dtype="U256"))
    meta = {"n": n, "n_pos": int(y.sum()), "n_neg": int(n - y.sum()),
            "partition_seeds": [SEED0] + PART_SEEDS,
            "note": "P0 = frozen split folds; P1-P4 generated greedily within dev."}
    json.dump(meta, open("results/formal_partitions_meta.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("wrote results/formal_partitions.npz")


if __name__ == "__main__":
    main()
