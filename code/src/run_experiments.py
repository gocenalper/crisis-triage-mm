"""Runs the full experiment matrix and appends one JSON line per
(run, evaluation condition) to results/runs.jsonl.

E1 main comparison      tasks x text encoder x fusion model x seeds
E2 modality ablation    test-time masking of each modality (+ Shapley, in analyze.py)
E3 robustness           random missing text/image at rates r, Gaussian noise on one modality
E4 Turkish              train EN -> test TR (cross-lingual), train TR -> test TR
E5 unseen earthquake    train without the two earthquakes, test on them
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import EARTHQUAKES, TASKS  # noqa: E402
from src.train import Cfg, Standardizer, fit, load_features, metrics, predict  # noqa: E402

FUSED = ["concat", "late", "gated"]
RATES = [0.0, 0.25, 0.5, 0.75, 1.0]
NOISE = [0.5, 1.0, 2.0]


def make_split(feats, meta, rows, enc, lang, std_i, std_t, lab):
    xt = feats[f"txt_{enc}_{lang}"][rows]
    return {"xi": std_i(feats["img"][rows]), "xt": std_t(xt),
            "y": np.array([lab[v] for v in meta.y_name.values[rows]], dtype=np.int64)}


def eval_conditions(model, te, rng, robust):
    """Standard conditions + optional robustness sweep. Yields (cond, metrics)."""
    n = len(te["y"])
    one, zero = np.ones(n, np.float32), np.zeros(n, np.float32)
    for cond, mi, mt in (("full", one, one), ("img_only", one, zero),
                         ("txt_only", zero, one), ("none", zero, zero)):
        yield cond, metrics(te["y"], predict(model, te["xi"], te["xt"], mi, mt).argmax(1))
    if not robust:
        return
    for r in RATES[1:-1]:
        drop = (rng.random(n) < r).astype(np.float32)
        yield f"miss_txt@{r}", metrics(te["y"], predict(model, te["xi"], te["xt"], one, 1 - drop).argmax(1))
        yield f"miss_img@{r}", metrics(te["y"], predict(model, te["xi"], te["xt"], 1 - drop, one).argmax(1))
    for s in NOISE:
        ni = te["xi"] + s * rng.standard_normal(te["xi"].shape).astype(np.float32)
        nt = te["xt"] + s * rng.standard_normal(te["xt"].shape).astype(np.float32)
        yield f"noise_img@{s}", metrics(te["y"], predict(model, ni, te["xt"]).argmax(1))
        yield f"noise_txt@{s}", metrics(te["y"], predict(model, te["xi"], nt).argmax(1))


def model_list():
    out = [("img", 0.0), ("txt", 0.0)]
    for m in FUSED:
        out += [(m, 0.0), (m, 0.3)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--out", default="results/runs.jsonl")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--encoders", default="mclip,mpnet")
    ap.add_argument("--only", default="E1,E4,E5")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fh = open(a.out, "a")
    only = set(a.only.split(","))

    def log(**row):
        fh.write(json.dumps(row) + "\n")
        fh.flush()

    t0 = time.time()
    for task in a.tasks.split(","):
        feats, meta = load_features(a.features, task)
        lab = {n: i for i, n in enumerate(sorted(meta.y_name.unique()))}
        split = meta.split.values
        tr_r, dv_r, te_r = (np.where(split == s)[0] for s in ("train", "dev", "test"))
        has_tr = ~np.isnan(feats["txt_mclip_tr"]).any(1)
        quake = meta.event_name.isin(EARTHQUAKES).values
        print(f"== {task}: train {len(tr_r)} dev {len(dv_r)} test {len(te_r)} classes {len(lab)}"
              f" | TR available {has_tr.mean():.2f}", flush=True)

        for enc in a.encoders.split(","):
            std_i = Standardizer(feats["img"][tr_r])
            std_t = Standardizer(feats[f"txt_{enc}_en"][tr_r])
            S = lambda rows, lang="en", si=std_i, st=std_t: make_split(feats, meta, rows, enc, lang, si, st, lab)  # noqa: E731
            tr, dv, te = S(tr_r), S(dv_r), S(te_r)
            te_tr = S(te_r[has_tr[te_r]], "tr") if has_tr[te_r].all() else None
            te_en_sub = S(te_r[has_tr[te_r]]) if te_tr is not None else None
            for model_name, md in model_list():
                if model_name == "img" and enc != "mclip":
                    continue  # image-only does not depend on the text encoder
                for seed in range(a.seeds):
                    base = dict(task=task, enc=enc, model=model_name, md=md, seed=seed)
                    cfg = Cfg(model=model_name, md=md, seed=seed)
                    rng = np.random.default_rng(1000 + seed)
                    model = None
                    if "E1" in only:
                        model, info = fit(cfg, tr, dv, len(lab))
                        for cond, m in eval_conditions(model, te, rng, robust=True):
                            log(exp="E1", **base, cond=cond, **m, **info)
                        if te_tr is not None and "E4" in only and model_name != "img":
                            for cond, m in eval_conditions(model, te_tr, rng, robust=False):
                                log(exp="E4", **base, train_lang="en", test_lang="tr", cond=cond, **m)
                    if "E4" in only and has_tr[tr_r].all() and model_name != "img":
                        st_tr = Standardizer(feats[f"txt_{enc}_tr"][tr_r])
                        trT = make_split(feats, meta, tr_r, enc, "tr", std_i, st_tr, lab)
                        dvT = make_split(feats, meta, dv_r, enc, "tr", std_i, st_tr, lab)
                        teT = make_split(feats, meta, te_r, enc, "tr", std_i, st_tr, lab)
                        modelT, _ = fit(cfg, trT, dvT, len(lab))
                        for cond, m in eval_conditions(modelT, teT, rng, robust=False):
                            log(exp="E4", **base, train_lang="tr", test_lang="tr", cond=cond, **m)
                    if "E5" in only and quake.any():
                        tr5 = tr_r[~quake[tr_r]]
                        dv5 = dv_r[~quake[dv_r]]
                        te5 = np.where(quake)[0]
                        si5 = Standardizer(feats["img"][tr5])
                        st5 = Standardizer(feats[f"txt_{enc}_en"][tr5])
                        A, B, C = (make_split(feats, meta, r, enc, "en", si5, st5, lab) for r in (tr5, dv5, te5))
                        if len(set(A["y"])) == len(lab):
                            model5, _ = fit(cfg, A, B, len(lab))
                            for cond, m in eval_conditions(model5, C, rng, robust=False):
                                log(exp="E5", **base, split="unseen_quake", cond=cond, **m)
                            for ev in EARTHQUAKES:
                                ev_r = np.where(meta.event_name.values == ev)[0]
                                for cond, m in eval_conditions(model5, make_split(feats, meta, ev_r, enc, "en", si5, st5, lab), rng, robust=False):
                                    log(exp="E5", **base, split=f"unseen_{ev}", cond=cond, **m)
                            # same official earthquake test rows for both models, so the two are comparable
                            te_q = te_r[quake[te_r]]
                            if len(te_q):
                                for cond, m in eval_conditions(model5, make_split(feats, meta, te_q, enc, "en", si5, st5, lab), rng, robust=False):
                                    log(exp="E5", **base, split="unseen_quake_test", cond=cond, **m)
                            if model is not None and len(te_q):
                                for cond, m in eval_conditions(model, S(te_q), rng, robust=False):
                                    log(exp="E5", **base, split="seen_quake_test", cond=cond, **m)
                print(f"   {task}/{enc}/{model_name}/md={md} done  ({time.time()-t0:.0f}s)", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
