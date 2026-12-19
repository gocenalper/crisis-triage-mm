"""Fill features/translations_tr.csv in 1024-tweet chunks with extract.translate (same model, order and
batch size as extract.py), so it survives interruptions; extract.py then reuses the cache."""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import TASKS, load_task
from src.extract import pick_device, translate
out = "features/translations_tr.csv"
tw = pd.concat([load_task("data/crisismmd_datasplit_all", t) for t in TASKS])[["tweet_id", "text_clean"]].drop_duplicates("tweet_id")
done = pd.read_csv(out, dtype=str, keep_default_na=False) if os.path.exists(out) else pd.DataFrame(columns=["tweet_id", "text_en", "text_tr"])
todo = tw[~tw.tweet_id.isin(done.tweet_id)]
for s in range(0, len(todo), 1024):
    c = todo.iloc[s:s + 1024]
    tr = translate(c.text_clean.tolist(), pick_device())
    done = pd.concat([done, pd.DataFrame({"tweet_id": c.tweet_id.values, "text_en": c.text_clean.values, "text_tr": tr})])
    done.to_csv(out, index=False)
    print("chunk", s, "of", len(todo), flush=True)
