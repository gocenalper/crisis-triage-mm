"""Writes a small synthetic feature set with the same layout as extract.py,
so the training / analysis code can be tested without the dataset."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import EVENTS  # noqa: E402

CLASSES = {"informative": 2, "humanitarian": 5, "damage": 3}


def main(out="features_synth", n=900, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    for task, k in CLASSES.items():
        y = rng.integers(0, k, n)
        ci, ct, cm = (rng.standard_normal((k, d)) for d in (512, 512, 768))
        img = ci[y] * 0.6 + rng.standard_normal((n, 512))
        mc = ct[y] * 0.4 + rng.standard_normal((n, 512))
        mp = cm[y] * 0.4 + rng.standard_normal((n, 768))
        feats = dict(img=img, txt_mclip_en=mc, txt_mpnet_en=mp,
                     txt_mclip_tr=mc + 0.5 * rng.standard_normal(mc.shape),
                     txt_mpnet_tr=mp + 0.5 * rng.standard_normal(mp.shape))
        np.savez_compressed(f"{out}/{task}.npz", **{a: b.astype(np.float32) for a, b in feats.items()})
        split = rng.choice(["train", "dev", "test"], n, p=[0.7, 0.1, 0.2])
        meta = pd.DataFrame(dict(task=task, split=split, event_name=rng.choice(EVENTS, n),
                                 tweet_id=[str(i) for i in range(n)], image_id="x", image="x",
                                 text_clean="t", y_name=[f"c{v}" for v in y], img_ok=True, text_tr="t"))
        meta.to_csv(f"{out}/{task}_meta.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:2])
