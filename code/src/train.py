"""Training / evaluation of fusion heads on cached embeddings."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models import build  # noqa: E402


@dataclass
class Cfg:
    model: str = "concat"
    md: float = 0.0           # modality-dropout prob per modality (train only)
    hid: int = 256
    p: float = 0.3
    lr: float = 1e-3
    wd: float = 1e-2
    bs: int = 128
    epochs: int = 60
    patience: int = 8
    seed: int = 0


def l2(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)


class Standardizer:
    def __init__(self, x):
        x = l2(x)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6

    def __call__(self, x):
        return ((l2(x) - self.mu) / self.sd).astype(np.float32)


def metrics(y, pred):
    return {"acc": accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
            "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0)}


def sample_masks(n, p, rng):
    """Drop each modality with prob p, never both."""
    mi = np.ones(n, np.float32)
    mt = np.ones(n, np.float32)
    if p <= 0:
        return mi, mt
    u = rng.random(n)
    mi[u < p] = 0
    mt[(u >= p) & (u < 2 * p)] = 0
    return mi, mt


def predict(model, xi, xt, mi=None, mt=None, bs=2048):
    n = len(xi)
    mi = np.ones(n, np.float32) if mi is None else mi.astype(np.float32)
    mt = np.ones(n, np.float32) if mt is None else mt.astype(np.float32)
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, n, bs):
            sl = slice(s, s + bs)
            outs.append(model(torch.from_numpy(xi[sl]), torch.from_numpy(xt[sl]),
                              torch.from_numpy(mi[sl]), torch.from_numpy(mt[sl])))
    return torch.cat(outs).numpy()


def fit(cfg: Cfg, tr, dv, n_cls):
    """tr / dv: dicts with xi, xt, y (float32 features, int labels)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = build(cfg.model, tr["xi"].shape[1], tr["xt"].shape[1], n_cls, hid=cfg.hid, p=cfg.p)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    lossf = torch.nn.CrossEntropyLoss()
    xi, xt, y = map(torch.from_numpy, (tr["xi"], tr["xt"], tr["y"]))
    best, best_state, bad, best_ep = -1.0, None, 0, 0
    n = len(y)
    for ep in range(cfg.epochs):
        model.train()
        perm = rng.permutation(n)
        mi_all, mt_all = sample_masks(n, cfg.md, rng)
        for s in range(0, n, cfg.bs):
            idx = perm[s:s + cfg.bs]
            out = model(xi[idx], xt[idx], torch.from_numpy(mi_all[idx]), torch.from_numpy(mt_all[idx]))
            loss = lossf(out, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        f1 = metrics(dv["y"], predict(model, dv["xi"], dv["xt"]).argmax(1))["f1_macro"]
        if f1 > best + 1e-4:
            best, bad, best_ep = f1, 0, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, {"dev_f1_macro": best, "best_epoch": best_ep}


def load_features(feat_dir, task):
    z = np.load(os.path.join(feat_dir, f"{task}.npz"))
    meta = pd.read_csv(os.path.join(feat_dir, f"{task}_meta.csv"), dtype={"tweet_id": str},
                       keep_default_na=False)
    meta["img_ok"] = meta["img_ok"].astype(str).str.lower().isin(["true", "1"])
    feats = {k: z[k] for k in z.files}
    keep = meta["img_ok"].values & ~np.isnan(feats["txt_mclip_en"]).any(1)
    return {k: v[keep] for k, v in feats.items()}, meta[keep].reset_index(drop=True)
