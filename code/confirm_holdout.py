"""One-shot sealed-test confirmation: S0 vs S4 (M0 verification), Q=41.

Train 3 MLP seeds on the full dev pool; 8 dropout draws per test molecule.
S0 = first draw of seed 0; S4 = verify top-41 by M0 risk (logistic fit on dev OOF).
"""
import json

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, MACCSkeys, rdMolDescriptors
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(4)

SEEDS = [20261126, 20261127, 20261128]
N_DRAWS = 8
EPOCHS = 100
BATCH = 64
H1, H2, DROPOUT = 256, 64, 0.5
LR, WD = 5e-4, 1e-3


class MLP(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, H1), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(H1, H2), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(H2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def maccs(smi):
    bv = MACCSkeys.GenMACCSKeys(Chem.MolFromSmiles(smi))
    a = np.zeros((167,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bv, a)
    return a


def desc(smi):
    m = Chem.MolFromSmiles(smi)
    return [Descriptors.MolWt(m), Crippen.MolLogP(m), rdMolDescriptors.CalcTPSA(m),
            rdMolDescriptors.CalcNumHBD(m), rdMolDescriptors.CalcNumHBA(m),
            rdMolDescriptors.CalcNumRotatableBonds(m), rdMolDescriptors.CalcNumRings(m),
            rdMolDescriptors.CalcFractionCSP3(m), m.GetNumHeavyAtoms(),
            rdMolDescriptors.CalcNumAromaticRings(m), rdMolDescriptors.CalcNumAliphaticRings(m),
            rdMolDescriptors.CalcNumHeteroatoms(m), rdMolDescriptors.CalcLabuteASA(m),
            rdMolDescriptors.CalcHallKierAlpha(m)]


def train(Xtr, ytr, seed):
    torch.manual_seed(seed)
    model = MLP(Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    npos = float(ytr.sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(ytr) - npos) / npos]))
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        perm = torch.randperm(len(Xt), generator=g)
        model.train()
        for i in range(0, len(Xt), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
    return model


def ber(y, d):
    p = int((y == 1).sum()); q = int((y == 0).sum())
    fn = int(((y == 1) & (d != 1)).sum()); fp = int(((y == 0) & (d != 0)).sum())
    return 0.5 * (fn / max(p, 1) + fp / max(q, 1)), fn, fp


def main():
    df = pd.read_csv("results/split_pampa.csv")
    df["scaffold"] = df["scaffold"].fillna("")
    dev = df[df["split"] == "dev"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    Xall = np.load("results/pilot_X.npy")
    dev_idx = np.load("results/pilot_dev_index.npy")
    test_idx = np.where(df["split"].to_numpy() == "test")[0]
    ydev = dev["Y"].to_numpy().astype(np.float32)
    ytest = test["Y"].to_numpy().astype(int)
    print("dev", len(dev), "test", len(test), "test pos/neg", int(ytest.sum()), int((1 - ytest).sum()))

    Mdev = np.stack([maccs(s) for s in dev["Drug"]])
    Ddev = np.array([desc(s) for s in dev["Drug"]], dtype=np.float32)
    Mtest = np.stack([maccs(s) for s in test["Drug"]])
    Dtest = np.array([desc(s) for s in test["Drug"]], dtype=np.float32)
    mu, sd = Ddev.mean(0), Ddev.std(0) + 1e-6
    Xdev = np.hstack([Xall[dev_idx], Mdev, (Ddev - mu) / sd]).astype(np.float32)
    Xtest = np.hstack([Xall[test_idx], Mtest, (Dtest - mu) / sd]).astype(np.float32)

    ptest = np.zeros((len(SEEDS), len(test), N_DRAWS), dtype=np.float32)
    for si, seed in enumerate(SEEDS):
        model = train(Xdev, ydev, seed)
        torch.manual_seed(seed + 5000)
        model.train()
        with torch.no_grad():
            Xt = torch.from_numpy(Xtest)
            for dd in range(N_DRAWS):
                ptest[si, :, dd] = torch.sigmoid(model(Xt)).numpy()
        print("seed", seed, "test AUC 8draw", round(float(roc_auc_score(ytest, ptest[si].mean(1))), 4))

    # test similarity to dev
    Xf = Xall.astype(np.float32)
    A = Xf[test_idx]; B = Xf[dev_idx]
    inter = A @ B.T
    union = A.sum(1)[:, None] + B.sum(1)[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        sim_test = np.where(union > 0, inter / union, 0.0).max(1)

    # dev OOF risk model (P0 seed0 t=1)
    d = np.load("results/formal_partitions.npz")
    y = d["y"].astype(int)
    draws = np.load("results/formal_draws.npy")
    fold = d["folds"][0]
    p1 = draws[0, 0, :, 0]
    sim_dev = np.load("results/pilot_simmax.npy")
    err = ((p1 >= 0.5).astype(int) != y).astype(int)
    Xrisk = np.column_stack([np.abs(p1 - 0.5), sim_dev])
    risk_model = LogisticRegression(max_iter=3000, C=1.0)
    risk_model.fit(Xrisk, err)

    p1_test = ptest[0, :, 0]
    d1 = (p1_test >= 0.5).astype(int)
    r_test = risk_model.predict_proba(np.column_stack([np.abs(p1_test - 0.5), sim_test]))[:, 1]
    Q = int(round(0.10 * len(test)))
    idx = np.argsort(-r_test)[:Q]
    d4 = d1.copy(); d4[idx] = ytest[idx]

    r0, fn0_full, fp0_full = ber(ytest, d1)
    r4, fn4_full, fp4_full = ber(ytest, d4)
    print("test S0 R", round(r0, 4), "FN", fn0_full, "FP", fp0_full)
    print("test S4 R", round(r4, 4), "FN", fn4_full, "FP", fp4_full, "Q", Q)

    # bootstrap by test scaffold
    scaf = test["scaffold"].to_numpy()
    groups = pd.unique(scaf)
    gidx = {g: np.where(scaf == g)[0] for g in groups}
    rng = np.random.default_rng(20261126)
    diffs = []
    for _ in range(2000):
        gs = rng.choice(groups, size=len(groups), replace=True)
        ii = np.concatenate([gidx[g] for g in gs])
        yy = ytest[ii]
        p = int((yy == 1).sum()); q = int((yy == 0).sum())
        fn0 = int(((yy == 1) & (d1[ii] != 1)).sum()); fp0 = int(((yy == 0) & (d1[ii] != 0)).sum())
        fn4 = int(((yy == 1) & (d4[ii] != 1)).sum()); fp4 = int(((yy == 0) & (d4[ii] != 0)).sum())
        diffs.append(0.5 * (fn4 / max(p, 1) + fp4 / max(q, 1)) - 0.5 * (fn0 / max(p, 1) + fp0 / max(q, 1)))
    print("test delta R (S4-S0):", round(float(np.mean(diffs)), 4),
          "CI", [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)])

    out = {"n_test": len(test), "test_pos": int(ytest.sum()), "test_neg": int((1 - ytest).sum()),
           "Q": Q, "S0": {"R": round(float(r0), 4), "FN": fn0_full, "FP": fp0_full},
           "S4": {"R": round(float(r4), 4), "FN": fn4_full, "FP": fp4_full},
           "delta": {"mean": round(float(np.mean(diffs)), 4),
                     "ci95": [round(float(np.percentile(diffs, 2.5)), 4),
                              round(float(np.percentile(diffs, 97.5)), 4)]},
           "test_auc_8draw_seed0": round(float(roc_auc_score(ytest, ptest[0].mean(1))), 4)}
    json.dump(out, open("results/formal_test.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote results/formal_test.json")


if __name__ == "__main__":
    main()
