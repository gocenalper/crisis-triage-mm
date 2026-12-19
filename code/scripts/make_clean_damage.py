"""Leakage check for the damage task: the official split is image-level, so some tweets
(same text, different image) occur in more than one split. Drop train rows whose tweet is
in dev/test and dev rows whose tweet is in test; the test set stays unchanged."""
import os
import sys

import numpy as np
import pandas as pd

src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
z = np.load(f"{src}/damage.npz")
meta = pd.read_csv(f"{src}/damage_meta.csv", dtype=str, keep_default_na=False)
ids = {s: set(meta.tweet_id[meta.split == s]) for s in ("dev", "test")}
drop = ((meta.split == "train") & meta.tweet_id.isin(ids["dev"] | ids["test"])) | \
       ((meta.split == "dev") & meta.tweet_id.isin(ids["test"]))
keep = ~drop.values
np.savez_compressed(f"{out}/damage.npz", **{k: z[k][keep] for k in z.files})
meta[keep].to_csv(f"{out}/damage_meta.csv", index=False)
print("dropped", meta.split[drop].value_counts().to_dict(), "kept", int(keep.sum()))
