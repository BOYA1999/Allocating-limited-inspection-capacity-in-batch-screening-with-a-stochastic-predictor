"""Formal training: 5 partitions x 3 model seeds x 5 folds MLP with dropout draws.

Saves:
  results/formal_draws.npy   (5, 3, 1628, 8) float32
  results/formal_rf.npy      (5, 1628) RF baseline (seed 0)
  results/formal_train_log.json
"""
import json
import time

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, MACCSkeys, rdMolDescriptors
from sklearn.ensemble import RandomForestClassifier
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
            nn.Linear(H2, 1),
        )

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


def train_mlp(Xtr, ytr, seed):
    torch.manual_seed(seed)
    model = MLP(Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    npos = float(ytr.sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(ytr) - npos) / npos]))
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(seed)
    last = 0.0
    for ep in range(EPOCHS):
        perm = torch.randperm(len(Xt), generator=g)
        model.train()
        ep_loss = 0.0
        for i in range(0, len(Xt), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(idx)
        last = ep_loss / len(Xt)
    return model, last


def main():
    df = pd.read_csv("results/split_pampa.csv")
    dev = df[df["split"] == "dev"].reset_index(drop=True)
    y = dev["Y"].to_numpy().astype(np.float32)
    n = len(dev)
    d = np.load("results/formal_partitions.npz")
    folds = d["folds"]
    Xfp = np.load("results/pilot_X.npy")[np.load("results/pilot_dev_index.npy")]
    M = np.stack([maccs(s) for s in dev["Drug"]])
    D = np.array([desc(s) for s in dev["Drug"]], dtype=np.float32)
    print("features", Xfp.shape, M.shape, D.shape)

    draws = np.zeros((5, len(SEEDS), n, N_DRAWS), dtype=np.float32)
    rf_pred = np.zeros((5, n), dtype=np.float32)
    log = {"model_seeds": SEEDS, "config": {"h1": H1, "h2": H2, "dropout": DROPOUT,
                                            "epochs": EPOCHS, "lr": LR, "wd": WD},
           "runs": []}
    t_start = time.time()
    for p in range(5):
        for si, seed in enumerate(SEEDS):
            per_fold = []
            for k in range(5):
                tr, te = folds[p] != k, folds[p] == k
                mu, sd = D[tr].mean(0), D[tr].std(0) + 1e-6
                Xtr = np.hstack([Xfp[tr], M[tr], (D[tr] - mu) / sd]).astype(np.float32)
                Xte = np.hstack([Xfp[te], M[te], (D[te] - mu) / sd]).astype(np.float32)
                model, loss = train_mlp(Xtr, y[tr], seed + k)
                torch.manual_seed(seed + 1000 + 10 * k)
                model.train()
                with torch.no_grad():
                    Xt = torch.from_numpy(Xte)
                    for dd in range(N_DRAWS):
                        draws[p, si, te, dd] = torch.sigmoid(model(Xt)).numpy()
                auc = roc_auc_score(y[te], draws[p, si, te].mean(1))
                per_fold.append((round(float(auc), 3), round(float(loss), 4)))
            print(f"P{p} seed {seed}: fold AUC {[x[0] for x in per_fold]}")
            log["runs"].append({"partition": p, "seed": seed,
                                "auc_1draw": round(float(roc_auc_score(y, draws[p, si, :, 0])), 4),
                                "fold_auc": [x[0] for x in per_fold],
                                "fold_loss": [x[1] for x in per_fold]})
        # RF baseline with seed 0
        for k in range(5):
            tr, te = folds[p] != k, folds[p] == k
            mu, sd = D[tr].mean(0), D[tr].std(0) + 1e-6
            Xtr = np.hstack([Xfp[tr], M[tr], (D[tr] - mu) / sd]).astype(np.float32)
            Xte = np.hstack([Xfp[te], M[te], (D[te] - mu) / sd]).astype(np.float32)
            rf = RandomForestClassifier(n_estimators=800, min_samples_leaf=5, max_features=0.1,
                                        class_weight="balanced_subsample", n_jobs=6,
                                        random_state=SEEDS[0] + k)
            rf.fit(Xtr, y[tr].astype(int))
            rf_pred[p, te] = rf.predict_proba(Xte)[:, 1]
        print(f"P{p} RF AUC {roc_auc_score(y, rf_pred[p]):.3f}")

    np.save("results/formal_draws.npy", draws)
    np.save("results/formal_rf.npy", rf_pred)
    log["elapsed_sec"] = round(time.time() - t_start, 1)
    log["pooled_auc"] = {
        "mlp_1draw": round(float(np.mean([roc_auc_score(y, draws[p, s, :, 0]) for p in range(5) for s in range(3)])), 4),
        "mlp_8draw": round(float(np.mean([roc_auc_score(y, draws[p, s].mean(1)) for p in range(5) for s in range(3)])), 4),
        "rf": round(float(np.mean([roc_auc_score(y, rf_pred[p]) for p in range(5)])), 4),
    }
    json.dump(log, open("results/formal_train_log.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("elapsed", log["elapsed_sec"], "pooled", log["pooled_auc"])


if __name__ == "__main__":
    main()
