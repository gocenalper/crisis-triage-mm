"""Label-noise check. In the informative and humanitarian tasks the official label is drawn at
random from the text label and the image label when they differ (see the dataset Readme).
Trains on the official split and scores test rows where both labels agree separately.
Usage: agreed_labels.py <task> <out.csv>"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import HUMANITARIAN_MERGE  # noqa: E402
from src.run_experiments import make_split, model_list  # noqa: E402
from src.train import Cfg, Standardizer, fit, load_features, metrics, predict  # noqa: E402

task, out = sys.argv[1:3]
raw = pd.concat(pd.read_csv(f, sep="\t", dtype=str, quoting=3, keep_default_na=False)
                for f in glob.glob(f"data/crisismmd_datasplit_all/task_{task}_text_img_*.tsv"))
if task == "humanitarian":
    raw[["label_text", "label_image"]] = raw[["label_text", "label_image"]].replace(HUMANITARIAN_MERGE)
assert raw.image_id.is_unique
agree = pd.Series((raw.label_text == raw.label_image).values, index=raw.image_id.values)

feats, meta = load_features("features", task)
lab = {n: i for i, n in enumerate(sorted(meta.y_name.unique()))}
tr_r, dv_r, te_r = (np.where(meta.split.values == s)[0] for s in ("train", "dev", "test"))
ok = agree.loc[meta.image_id.values[te_r]].values
si, st = Standardizer(feats["img"][tr_r]), Standardizer(feats["txt_mclip_en"][tr_r])
tr, dv, te = (make_split(feats, meta, r, "mclip", "en", si, st, lab) for r in (tr_r, dv_r, te_r))
rows = []
for name, md in model_list():
    for seed in range(5):
        model, _ = fit(Cfg(model=name, md=md, seed=seed), tr, dv, len(lab))
        pred = predict(model, te["xi"], te["xt"]).argmax(1)
        for sub, m in (("all", np.ones(len(ok), bool)), ("agree", ok), ("differ", ~ok)):
            rows.append(dict(task=task, model=name, md=md, seed=seed, rows=sub, n=int(m.sum()),
                             **metrics(te["y"][m], pred[m])))
    print(task, name, md, flush=True)
pd.DataFrame(rows).to_csv(out, index=False)
