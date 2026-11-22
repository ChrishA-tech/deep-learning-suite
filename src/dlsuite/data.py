"""Real-data loaders for the four tasks.

Every source is reachable from a restricted network (GitHub raw) or bundled with
scikit-learn (digits). No pretrained weights or gated hubs are required.
"""
from __future__ import annotations
import re
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

DATA = Path("data"); DATA.mkdir(exist_ok=True)


def _cache(url: str, name: str) -> Path:
    p = DATA / name
    if not p.exists():
        p.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    return p


def _loaders(tensors_tr, tensors_va, tensors_te, bs=64):
    mk = lambda t, sh: DataLoader(TensorDataset(*t), batch_size=bs, shuffle=sh)
    return mk(tensors_tr, True), mk(tensors_va, False), mk(tensors_te, False)


# ---------------- Vision: handwritten digits (sklearn, bundled, real) ----------
def vision(bs=64):
    from sklearn.datasets import load_digits
    d = load_digits()
    X = (d.images / 16.0).astype("float32")[:, None, :, :]  # N,1,8,8
    y = d.target.astype("int64")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=42)
    t = lambda a: torch.tensor(a)
    tr, va, te = _loaders((t(Xtr), t(ytr)), (t(Xva), t(yva)), (t(Xte), t(yte)), bs)
    return tr, va, te, {"n_classes": 10}


# ---------------- Time-series: daily minimum temperatures (GitHub) -------------
def timeseries(window=30, bs=64):
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv"
    df = pd.read_csv(_cache(url, "daily-min-temperatures.csv"))
    s = df["Temp"].astype("float32").values
    mu, sd = s.mean(), s.std()
    s = (s - mu) / sd
    X = np.stack([s[i:i + window] for i in range(len(s) - window)])[:, :, None].astype("float32")
    y = s[window:].astype("float32")[:, None]
    n = len(X); a, b = int(n * 0.7), int(n * 0.85)  # temporal split, no shuffle
    t = lambda z: torch.tensor(z)
    tr, va, te = _loaders((t(X[:a]), t(y[:a])), (t(X[a:b]), t(y[a:b])), (t(X[b:]), t(y[b:])), bs)
    naive = float(np.mean(np.abs(y[b:, 0] - X[b:, -1, 0])))  # last-value baseline MAE (standardised)
    return tr, va, te, {"window": window, "naive_mae": round(naive, 4), "std": float(sd)}


# ---------------- Text: SMS spam (GitHub), char-level, from scratch ------------
def text(max_len=100, bs=64):
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    df = pd.read_csv(_cache(url, "sms.tsv"), sep="\t", header=None, names=["label", "msg"])
    y = (df["label"] == "spam").astype("int64").values
    vocab = {c: i + 1 for i, c in enumerate(sorted(set("".join(df["msg"].str.lower()))))}  # 0 = pad

    def enc(s):
        ids = [vocab.get(c, 0) for c in s.lower()[:max_len]]
        return ids + [0] * (max_len - len(ids))
    X = np.array([enc(s) for s in df["msg"]], dtype="int64")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=42)
    t = lambda a: torch.tensor(a)
    tr, va, te = _loaders((t(Xtr), t(ytr)), (t(Xva), t(yva)), (t(Xte), t(yte)), bs)
    return tr, va, te, {"vocab_size": len(vocab) + 1, "max_len": max_len, "n_classes": 2,
                        "spam_rate": round(float(y.mean()), 4)}


# ---------------- Recommender: MovieTweetings ratings (GitHub) -----------------
def recsys(bs=1024, max_rows=120_000):
    url = "https://raw.githubusercontent.com/sidooms/MovieTweetings/master/latest/ratings.dat"
    raw = _cache(url, "ratings.dat").read_text().strip().splitlines()[:max_rows]
    rows = [r.split("::") for r in raw]
    df = pd.DataFrame(rows, columns=["user", "item", "rating", "ts"])
    df["rating"] = df["rating"].astype("float32")
    uidx = {u: i for i, u in enumerate(df["user"].unique())}
    iidx = {m: i for i, m in enumerate(df["item"].unique())}
    df["u"] = df["user"].map(uidx); df["i"] = df["item"].map(iidx)
    tr, te = train_test_split(df, test_size=0.1, random_state=42)
    tr, va = train_test_split(tr, test_size=0.1, random_state=42)

    def mk(d, sh):
        ds = TensorDataset(torch.tensor(d["u"].values), torch.tensor(d["i"].values),
                           torch.tensor(d["rating"].values))
        return DataLoader(ds, batch_size=bs, shuffle=sh, collate_fn=_recsys_collate)
    meta = {"n_users": len(uidx), "n_items": len(iidx),
            "global_mean": round(float(df["rating"].mean()), 4),
            "baseline_rmse": round(float(((te["rating"] - df["rating"].mean()) ** 2).mean() ** 0.5), 4)}
    return mk(tr, True), mk(va, False), mk(te, False), meta


def _recsys_collate(batch):
    u = torch.stack([b[0] for b in batch]); i = torch.stack([b[1] for b in batch])
    r = torch.stack([b[2] for b in batch])
    return (u, i), r
