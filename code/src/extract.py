"""Frozen-encoder feature extraction (run once, on a machine with internet).

Image: CLIP ViT-B/32 image tower (sentence-transformers `clip-ViT-B-32`).
Text:  (a) `clip-ViT-B-32-multilingual-v1`: multilingual text tower distilled
           into the same CLIP space, so English and Turkish tweets land next
           to the image embeddings;
       (b) `paraphrase-multilingual-mpnet-base-v2`: stronger multilingual
           sentence encoder, not aligned with images.
Turkish: test/dev tweets (optionally all) are machine translated EN->TR with
         Helsinki-NLP/opus-mt-tc-big-en-tr and embedded with both text encoders.

Output: features/<task>.npz with arrays img, txt_mclip_en, txt_mpnet_en,
txt_mclip_tr, txt_mpnet_tr (NaN rows where a translation was not made),
plus features/<task>_meta.csv and features/translations_tr.csv.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import TASKS, load_task  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_image(path):
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def embed_images(model, paths, bs):
    out = np.full((len(paths), 512), np.nan, dtype=np.float32)
    for s in range(0, len(paths), bs):
        chunk = paths[s:s + bs]
        imgs = [load_image(p) for p in chunk]
        ok = [i for i, im in enumerate(imgs) if im is not None]
        if ok:
            e = model.encode([imgs[i] for i in ok], batch_size=bs,
                             convert_to_numpy=True, show_progress_bar=False)
            out[[s + i for i in ok]] = e
        print(f"  images {min(s + bs, len(paths))}/{len(paths)}", flush=True)
    return out


def translate(texts, device, bs=32, model_name="Helsinki-NLP/opus-mt-tc-big-en-tr"):
    from transformers import MarianMTModel, MarianTokenizer
    tok = MarianTokenizer.from_pretrained(model_name)
    mdl = MarianMTModel.from_pretrained(model_name).to(device).eval()
    import torch
    out = []
    for s in range(0, len(texts), bs):
        batch = [t if t else "." for t in texts[s:s + bs]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=128).to(device)
        with torch.no_grad():
            gen = mdl.generate(**enc, num_beams=4, max_new_tokens=160)
        out += tok.batch_decode(gen, skip_special_tokens=True)
        print(f"  translated {min(s + bs, len(texts))}/{len(texts)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="CrisisMMD_v2.0 folder (contains data_image/)")
    ap.add_argument("--splits", required=True, help="folder with the task_*_text_img_*.tsv files")
    ap.add_argument("--out", default="features")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--translate", choices=["none", "eval", "all"], default="all",
                    help="which tweets to translate to Turkish")
    ap.add_argument("--limit", type=int, default=0, help="debug: rows per task")
    a = ap.parse_args()

    from sentence_transformers import SentenceTransformer
    dev = pick_device()
    print("device:", dev)
    os.makedirs(a.out, exist_ok=True)

    frames = {t: load_task(a.splits, t) for t in TASKS}
    if a.limit:
        frames = {t: f.groupby("split").head(a.limit).reset_index(drop=True)
                  for t, f in frames.items()}

    # Translations are shared across tasks (keyed by tweet_id).
    tr_path = os.path.join(a.out, "translations_tr.csv")
    tweets = pd.concat(frames.values())[["tweet_id", "text_clean", "split"]]
    if a.translate == "eval":
        tweets = tweets[tweets.split != "train"]
    tweets = tweets.drop_duplicates("tweet_id")
    if a.translate != "none":
        done = pd.read_csv(tr_path, dtype=str, keep_default_na=False) if os.path.exists(tr_path) \
            else pd.DataFrame(columns=["tweet_id", "text_en", "text_tr"])
        todo = tweets[~tweets.tweet_id.isin(done.tweet_id)]
        if len(todo):
            print(f"translating {len(todo)} tweets")
            tr = translate(todo.text_clean.tolist(), dev)
            done = pd.concat([done, pd.DataFrame({"tweet_id": todo.tweet_id.values,
                                                  "text_en": todo.text_clean.values,
                                                  "text_tr": tr})])
            done.to_csv(tr_path, index=False)
        tr_map = dict(zip(done.tweet_id, done.text_tr))
    else:
        tr_map = {}

    img_model = SentenceTransformer("clip-ViT-B-32", device=dev)
    mclip = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1", device=dev)
    mpnet = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", device=dev)

    img_cache: dict[str, np.ndarray] = {}
    for task, df in frames.items():
        print(f"[{task}] {len(df)} pairs")
        paths = [os.path.join(a.root, p) for p in df.image]
        need = sorted(set(paths) - img_cache.keys())
        if need:
            for p, e in zip(need, embed_images(img_model, need, a.bs)):
                img_cache[p] = e
        img = np.stack([img_cache[p] for p in paths])
        feats = {"img": img}
        en = df.text_clean.tolist()
        feats["txt_mclip_en"] = mclip.encode(en, batch_size=a.bs, convert_to_numpy=True, show_progress_bar=True)
        feats["txt_mpnet_en"] = mpnet.encode(en, batch_size=a.bs, convert_to_numpy=True, show_progress_bar=True)
        has_tr = np.array([t in tr_map for t in df.tweet_id])
        trs = [tr_map[t] for t in df.tweet_id[has_tr]]
        for name, m in (("mclip", mclip), ("mpnet", mpnet)):
            arr = np.full_like(feats[f"txt_{name}_en"], np.nan)
            if trs:
                arr[has_tr] = m.encode(trs, batch_size=a.bs, convert_to_numpy=True, show_progress_bar=True)
            feats[f"txt_{name}_tr"] = arr
        np.savez_compressed(os.path.join(a.out, f"{task}.npz"),
                            **{k: v.astype(np.float32) for k, v in feats.items()})
        meta = df.drop(columns=["tweet_text"]).copy()
        meta["img_ok"] = ~np.isnan(img).any(1)
        meta["text_tr"] = [tr_map.get(t, "") for t in df.tweet_id]
        meta.to_csv(os.path.join(a.out, f"{task}_meta.csv"), index=False)
        print(f"[{task}] saved; missing images: {int((~meta.img_ok).sum())}")


if __name__ == "__main__":
    main()
