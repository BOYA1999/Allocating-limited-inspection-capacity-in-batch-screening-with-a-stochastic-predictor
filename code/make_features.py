"""Pilot features: Morgan fingerprints + scaffold-grouped split + similarity.

Outputs (results/):
  pilot_X.npy          uint8 (2035, 2048) Morgan FP, radius 2
  pilot_meta.csv       Drug_ID, Y, split, fold, scaffold (row order = X order)
  pilot_dev_index.npy  row indices of development-pool molecules
  pilot_simmax.npy     max Tanimoto similarity of each dev molecule to its fold's
                       training molecules (aligned with pilot_dev_index order)
"""
import os

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

SPLIT = "results/split_pampa.csv"
N_BITS = 2048
RADIUS = 2


def fp_bits(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return np.zeros(N_BITS, dtype=np.uint8)
    bv = AllChem.GetMorganFingerprintAsBitVect(m, RADIUS, nBits=N_BITS, useChirality=False)
    arr = np.zeros((N_BITS,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bv, arr)
    return arr


def main():
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv(SPLIT)
    X = np.stack([fp_bits(s) for s in df["Drug"]]).astype(np.uint8)
    np.save("results/pilot_X.npy", X)
    df[["Drug_ID", "Y", "split", "fold", "scaffold"]].to_csv("results/pilot_meta.csv", index=False)
    print("X:", X.shape, "dtype", X.dtype, "| bits set mean", X.sum(1).mean())

    dev_mask = (df["split"] == "dev").to_numpy()
    dev_index = np.where(dev_mask)[0]
    np.save("results/pilot_dev_index.npy", dev_index)
    print("dev rows:", len(dev_index))

    Xf = X.astype(np.float32)
    simmax = np.zeros(len(dev_index), dtype=np.float32)
    pos = {idx: i for i, idx in enumerate(dev_index)}
    for k in range(5):
        tr = np.where(dev_mask & (df["fold"].to_numpy() != k))[0]
        te = np.where(dev_mask & (df["fold"].to_numpy() == k))[0]
        A = Xf[te]
        B = Xf[tr]
        inter = A @ B.T
        a = A.sum(1)[:, None]
        b = B.sum(1)[None, :]
        union = a + b - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            sim = np.where(union > 0, inter / union, 0.0)
        m = sim.max(1)
        for j, row in enumerate(te):
            simmax[pos[row]] = float(m[j])
        print(f"fold {k}: train {len(tr)} test {len(te)} sim mean {m.mean():.3f} max {m.max():.3f}")
    np.save("results/pilot_simmax.npy", simmax)
    print("simmax quantiles:", np.quantile(simmax, [0, .1, .5, .9, 1]).round(3))


if __name__ == "__main__":
    main()
