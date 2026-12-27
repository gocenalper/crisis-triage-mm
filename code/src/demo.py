"""Interactive demo: classify one tweet and/or image on all three tasks.

Three sub-commands:

  train     fit one demo model per task on the cached features and save it
            python -m src.demo train --features features --out models
  predict   classify a single post from the command line
            python -m src.demo predict --models models --image photo.jpg --text "..."
  app       start a local web app (Gradio) for trying posts by hand
            python -m src.demo app --models models [--examples demo_examples]

The demo model is the gated fusion head with modality dropout (p = 0.3) on
the multilingual CLIP text encoder: it was among the best fusion models in E1
and it was trained to cope with a missing image or a missing tweet, which is
the situation a triage tool meets in practice. Each saved model stores its
label names, the feature standardiser and its own dev/test scores.

The `examples` sub-command copies a few earthquake posts from the CrisisMMD
test split into a folder the app can show as clickable examples. That folder
holds dataset content, so it is not part of the repository.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import EARTHQUAKES, TASKS, clean_tweet  # noqa: E402

DEMO_MODEL, DEMO_MD, DEMO_ENC = "gated", 0.3, "mclip"
IMG_ENCODER = "clip-ViT-B-32"
TXT_ENCODER = "sentence-transformers/clip-ViT-B-32-multilingual-v1"

TASK_TITLES = {
    "informative": "Is it useful for responders?",
    "humanitarian": "What kind of help does it concern?",
    "damage": "How severe is the damage?",
}
LABEL_NAMES = {
    "informative": "Informative",
    "not_informative": "Not informative",
    "affected_individuals": "Affected individuals",
    "infrastructure_and_utility_damage": "Infrastructure and utility damage",
    "not_humanitarian": "Not humanitarian",
    "other_relevant_information": "Other relevant information",
    "rescue_volunteering_or_donation_effort": "Rescue, volunteering or donation",
    "severe_damage": "Severe damage",
    "mild_damage": "Mild damage",
    "little_or_no_damage": "Little or no damage",
}


def pretty(label: str) -> str:
    return LABEL_NAMES.get(label, label.replace("_", " ").capitalize())


# --------------------------------------------------------------------------- train

def train(features: str, out: str, seed: int = 0) -> None:
    import torch
    from src.run_experiments import make_split
    from src.train import Cfg, Standardizer, fit, load_features, metrics, predict

    os.makedirs(out, exist_ok=True)
    for task in TASKS:
        feats, meta = load_features(features, task)
        lab = {n: i for i, n in enumerate(sorted(meta.y_name.unique()))}
        split = meta.split.values
        tr_r, dv_r, te_r = (np.where(split == s)[0] for s in ("train", "dev", "test"))
        std_i = Standardizer(feats["img"][tr_r])
        std_t = Standardizer(feats[f"txt_{DEMO_ENC}_en"][tr_r])
        tr, dv, te = (make_split(feats, meta, r, DEMO_ENC, "en", std_i, std_t, lab)
                      for r in (tr_r, dv_r, te_r))
        cfg = Cfg(model=DEMO_MODEL, md=DEMO_MD, seed=seed)
        model, info = fit(cfg, tr, dv, len(lab))
        n = len(te["y"])
        one, zero = np.ones(n, np.float32), np.zeros(n, np.float32)
        scores = {c: metrics(te["y"], predict(model, te["xi"], te["xt"], mi, mt).argmax(1))
                  for c, mi, mt in (("both", one, one), ("image_only", one, zero),
                                    ("text_only", zero, one))}
        torch.save({
            "task": task, "model": DEMO_MODEL, "md": DEMO_MD, "enc": DEMO_ENC,
            "hid": cfg.hid, "p": cfg.p, "seed": seed,
            "labels": sorted(lab, key=lab.get),
            "d_img": tr["xi"].shape[1], "d_txt": tr["xt"].shape[1],
            "std_img": [std_i.mu.tolist(), std_i.sd.tolist()],
            "std_txt": [std_t.mu.tolist(), std_t.sd.tolist()],
            "state_dict": model.state_dict(),
            "dev_f1_macro": info["dev_f1_macro"],
            "test": scores,
        }, os.path.join(out, f"{task}.pt"))
        print(f"[{task}] saved  dev F1 {100 * info['dev_f1_macro']:.1f}  "
              f"test F1 both {100 * scores['both']['f1_macro']:.1f} | "
              f"image only {100 * scores['image_only']['f1_macro']:.1f} | "
              f"text only {100 * scores['text_only']['f1_macro']:.1f}", flush=True)


# --------------------------------------------------------------------------- predict

class Predictor:
    """Frozen encoders plus the three saved fusion heads."""

    def __init__(self, models_dir: str, device: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer
        from src.extract import pick_device
        from src.models import build

        self.torch = torch
        dev = device or pick_device()
        self.img_enc = SentenceTransformer(IMG_ENCODER, device=dev)
        self.txt_enc = SentenceTransformer(TXT_ENCODER, device=dev)
        self.heads = {}
        for task in TASKS:
            ck = torch.load(os.path.join(models_dir, f"{task}.pt"), map_location="cpu",
                            weights_only=False)
            net = build(ck["model"], ck["d_img"], ck["d_txt"], len(ck["labels"]),
                        hid=ck["hid"], p=ck["p"])
            net.load_state_dict(ck["state_dict"])
            net.eval()
            ck["net"] = net
            ck["std_img"] = [np.asarray(v, np.float32) for v in ck["std_img"]]
            ck["std_txt"] = [np.asarray(v, np.float32) for v in ck["std_txt"]]
            self.heads[task] = ck

    @staticmethod
    def _std(x, mu_sd):
        x = x / max(float(np.linalg.norm(x)), 1e-8)
        return ((x - mu_sd[0]) / mu_sd[1]).astype(np.float32)[None]

    def __call__(self, image=None, text: str = "") -> dict:
        """image: PIL image or None; text: raw tweet ('' = no text).
        Returns {task: {"both"|"image_only"|"text_only": {label: prob}, "gate_image": g}}"""
        torch = self.torch
        text = clean_tweet(text or "")
        has_img, has_txt = image is not None, bool(text)
        if not (has_img or has_txt):
            raise ValueError("give an image, a tweet, or both")
        ei = self.img_enc.encode([image.convert("RGB")], convert_to_numpy=True)[0] if has_img else None
        et = self.txt_enc.encode([text], convert_to_numpy=True)[0] if has_txt else None
        out = {}
        for task, ck in self.heads.items():
            d_i, d_t = ck["d_img"], ck["d_txt"]
            xi = torch.from_numpy(self._std(ei, ck["std_img"]) if has_img else np.zeros((1, d_i), np.float32))
            xt = torch.from_numpy(self._std(et, ck["std_txt"]) if has_txt else np.zeros((1, d_t), np.float32))
            res = {}
            conds = [("both", float(has_img), float(has_txt))]
            if has_img and has_txt:
                conds += [("image_only", 1.0, 0.0), ("text_only", 0.0, 1.0)]
            gate = None
            for cond, mi, mt in conds:
                with torch.no_grad():
                    logits = ck["net"](xi, xt, torch.tensor([mi]), torch.tensor([mt]))
                p = torch.softmax(logits, 1)[0].numpy()
                res[cond] = {lab: float(v) for lab, v in zip(ck["labels"], p)}
                if cond == "both" and getattr(ck["net"], "last_gate", None) is not None:
                    gate = float(ck["net"].last_gate.mean())
            res["gate_image"] = gate if (has_img and has_txt) else None
            out[task] = res
        return out


def load_scores(models_dir: str) -> dict:
    """Test scores stored with the saved models: {task: {"both"|"image_only"|"text_only": metrics}}."""
    import torch
    return {t: torch.load(os.path.join(models_dir, f"{t}.pt"), map_location="cpu",
                          weights_only=False)["test"] for t in TASKS}


def top(probs: dict) -> tuple[str, float]:
    lab = max(probs, key=probs.get)
    return lab, probs[lab]


# --------------------------------------------------------------------------- app

CSS = """
.gradio-container {max-width: 1240px !important; margin: auto;}
#title h1 {font-size: 24px; margin: 0;}
#title p {margin: 2px 0 0 0; color: #555; font-size: 13px;}
#btn-go {background: #111 !important; color: #fff !important; border-color: #111 !important;}
.tri-wrap {display: grid; grid-template-columns: 1fr; gap: 8px;}
.tri-card {border: 1px solid #d8d8d8; border-radius: 9px; padding: 8px 12px; background: #fff;}
.tri-q {font-size: 12.5px; color: #666; margin: 0;}
.tri-ans {font-size: 19px; font-weight: 700; margin: 0 0 4px 0; color: #111;}
.tri-row {display: grid; grid-template-columns: 230px 1fr 44px; align-items: center;
          gap: 8px; font-size: 12.5px; margin: 1px 0; color: #222;}
.tri-bar {height: 9px; background: #eee; border-radius: 5px; overflow: hidden;}
.tri-bar > div {height: 100%; background: #555;}
.tri-row.win .tri-bar > div {background: #111;}
.tri-row.win {font-weight: 700;}
.tri-mod {font-size: 12px; color: #444; margin-top: 5px; border-top: 1px dashed #ddd; padding-top: 4px;}
.tri-empty {color: #777; font-size: 14px; padding: 18px;}
.tri-note {font-size: 12.5px; color: #555; margin: 0 0 6px 0;}
"""


def render(res: dict, has_img: bool, has_txt: bool) -> str:
    used = ("image and tweet" if has_img and has_txt else
            "image only (no tweet given)" if has_img else "tweet only (no image given)")
    parts = [f'<div class="tri-note">Inputs used: <b>{used}</b></div><div class="tri-wrap">']
    for task in TASKS:
        r = res[task]
        lab, p = top(r["both"])
        rows = []
        for l, v in sorted(r["both"].items(), key=lambda kv: -kv[1]):
            win = " win" if l == lab else ""
            rows.append(f'<div class="tri-row{win}"><span>{html.escape(pretty(l))}</span>'
                        f'<div class="tri-bar"><div style="width:{100 * v:.1f}%"></div></div>'
                        f'<span>{100 * v:.0f}%</span></div>')
        mod = ""
        if "image_only" in r:
            li, pi = top(r["image_only"])
            lt, pt = top(r["text_only"])
            g = r.get("gate_image")
            gate = f" · gate on image {100 * g:.0f}%" if g is not None else ""
            mod = (f'<div class="tri-mod">Image alone: <b>{html.escape(pretty(li))}</b> ({100 * pi:.0f}%)'
                   f' · Tweet alone: <b>{html.escape(pretty(lt))}</b> ({100 * pt:.0f}%){gate}</div>')
        parts.append(f'<div class="tri-card" id="card-{task}"><p class="tri-q">{TASK_TITLES[task]}</p>'
                     f'<p class="tri-ans">{html.escape(pretty(lab))} '
                     f'<span style="font-weight:400;font-size:15px;color:#555">{100 * p:.0f}%</span></p>'
                     + "".join(rows) + mod + "</div>")
    parts.append("</div>")
    return "".join(parts)


def load_examples(folder: str | None) -> list[list]:
    if not folder:
        return []
    path = os.path.join(folder, "examples.json")
    if not os.path.exists(path):
        return []
    items = json.load(open(path))
    return [[os.path.join(folder, it["image"]) if it.get("image") else None, it.get("text", "")]
            for it in items]


def build_app(predictor, examples: list[list] | None = None, scores: dict | None = None):
    import gradio as gr
    from PIL import Image

    def run(img_path, text):
        has_img, has_txt = bool(img_path), bool(clean_tweet(text or ""))
        if not (has_img or has_txt):
            return '<div class="tri-empty">Add a photo, a tweet, or both, then press Classify.</div>'
        image = Image.open(img_path) if has_img else None
        return render(predictor(image, text), has_img, has_txt)

    score_line = ""
    if scores:
        score_line = " · ".join(f"{t}: {100 * s:.1f}" for t, s in scores.items())
        score_line = f"<p>Test macro-F1 of these models (image + tweet): {score_line}</p>"

    with gr.Blocks(title="Earthquake post triage") as app:
        gr.HTML('<div id="title"><h1>Post-earthquake social media triage</h1>'
                '<p>Frozen CLIP image encoder + multilingual text encoder, gated fusion with '
                'modality dropout, trained on CrisisMMD. English or Turkish tweets. '
                'Either input may be left empty.</p>' + score_line + '</div>')
        with gr.Row():
            with gr.Column(scale=5):
                img = gr.Image(type="filepath", label="Photo from the post", height=300,
                               elem_id="in-image", sources=["upload"])
                txt = gr.Textbox(label="Tweet text", lines=3, elem_id="in-text",
                                 placeholder="Paste the tweet here (English or Turkish)")
                with gr.Row():
                    clear = gr.Button("Clear", elem_id="btn-clear")
                    go = gr.Button("Classify", variant="primary", elem_id="btn-go")
            with gr.Column(scale=6):
                out = gr.HTML('<div class="tri-empty">Results appear here.</div>', elem_id="out")
        if examples:
            gr.Examples(examples, [img, txt], label="Earthquake posts from the CrisisMMD test split",
                        elem_id="examples")
        go.click(run, [img, txt], out)
        txt.submit(run, [img, txt], out)
        clear.click(lambda: (None, "", '<div class="tri-empty">Results appear here.</div>'),
                    None, [img, txt, out])
    return app


# --------------------------------------------------------------------------- examples

def make_examples(features: str, root: str, out: str, n: int = 4, seed: int = 0) -> None:
    """Pick a few earthquake test posts (one per humanitarian class where possible)."""
    from src.train import load_features
    _, meta = load_features(features, "humanitarian")
    te = meta[(meta.split == "test") & meta.event_name.isin(EARTHQUAKES)]
    te = te[te.text_clean.str.len().between(40, 200)]
    rng = np.random.default_rng(seed)
    picks = []
    for lab in ["infrastructure_and_utility_damage", "rescue_volunteering_or_donation_effort",
                "affected_individuals", "not_humanitarian", "other_relevant_information"]:
        cand = te[te.y_name == lab]
        if len(cand):
            picks.append(cand.iloc[int(rng.integers(len(cand)))])
        if len(picks) == n:
            break
    os.makedirs(out, exist_ok=True)
    items = []
    for i, row in enumerate(picks):
        ext = os.path.splitext(row.image)[1] or ".jpg"
        name = f"ex{i + 1}{ext}"
        shutil.copy(os.path.join(root, row.image), os.path.join(out, name))
        items.append({"image": name, "text": row.text_clean, "event": row.event_name,
                      "gold_humanitarian": row.y_name, "tweet_id": row.tweet_id,
                      "text_tr": row.get("text_tr", "")})
    json.dump(items, open(os.path.join(out, "examples.json"), "w"), indent=1, ensure_ascii=False)
    print(f"wrote {len(items)} examples to {out}")


# --------------------------------------------------------------------------- cli

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--features", default="features")
    t.add_argument("--out", default="models")
    t.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("predict")
    p.add_argument("--models", default="models")
    p.add_argument("--image")
    p.add_argument("--text", default="")
    a_ = sub.add_parser("app")
    a_.add_argument("--models", default="models")
    a_.add_argument("--examples")
    a_.add_argument("--port", type=int, default=7860)
    a_.add_argument("--share", action="store_true")
    e = sub.add_parser("examples")
    e.add_argument("--features", default="features")
    e.add_argument("--root", required=True, help="CrisisMMD_v2.0 folder")
    e.add_argument("--out", default="demo_examples")
    e.add_argument("--n", type=int, default=4)
    a = ap.parse_args()

    if a.cmd == "train":
        train(a.features, a.out, a.seed)
    elif a.cmd == "examples":
        make_examples(a.features, a.root, a.out, a.n)
    elif a.cmd == "predict":
        from PIL import Image
        pred = Predictor(a.models)
        img = Image.open(a.image) if a.image else None
        res = pred(img, a.text)
        for task in TASKS:
            lab, pr = top(res[task]["both"])
            print(f"{task:13s} {pretty(lab)} ({100 * pr:.0f}%)")
        print(json.dumps(res, indent=1))
    else:
        pred = Predictor(a.models)
        scores = {t: s["both"]["f1_macro"] for t, s in load_scores(a.models).items()}
        app = build_app(pred, load_examples(a.examples), scores)
        app.launch(server_port=a.port, share=a.share, css=CSS)


if __name__ == "__main__":
    main()
