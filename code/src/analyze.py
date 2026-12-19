"""Builds the tables (markdown + csv) and figures from results/runs.jsonl."""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TASK_ORDER = ["informative", "humanitarian", "damage"]
MODEL_ORDER = ["img", "txt", "concat", "late", "gated"]


def tag(row):
    return row["model"] + ("+MD" if row["md"] > 0 else "")


def ms(s):
    return f"{100*s.mean():.1f} ± {100*s.std(ddof=0):.1f}"


def to_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def order_key(df):
    t = df["task"].map({k: i for i, k in enumerate(TASK_ORDER)})
    m = df["model"].map({k: i for i, k in enumerate(MODEL_ORDER)})
    return t * 100 + m * 2 + (df["md"] > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs.jsonl")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figs", default=None)
    a = ap.parse_args()
    figs = a.figs or a.out
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(figs, exist_ok=True)
    df = pd.DataFrame([json.loads(line) for line in open(a.runs)])
    df["name"] = df.apply(tag, axis=1)
    md = []

    # ---- T1 main comparison (full test set)
    e1 = df[df.exp == "E1"]
    full = e1[e1.cond == "full"]
    g = full.groupby(["task", "enc", "model", "md", "name"])
    t1 = g.agg(acc=("acc", ms), f1_macro=("f1_macro", ms), f1_weighted=("f1_weighted", ms),
               n=("seed", "count")).reset_index()
    t1 = t1.iloc[order_key(t1).argsort(kind="stable")]
    t1.to_csv(f"{a.out}/t1_main.csv", index=False)
    md += ["## T1. Main comparison (test, mean ± std over seeds, %)", "",
           to_md(t1[["task", "enc", "name", "acc", "f1_macro", "f1_weighted", "n"]]), ""]

    # ---- T2 modality contribution
    piv = e1[e1.cond.isin(["full", "img_only", "txt_only", "none"])].pivot_table(
        index=["task", "enc", "model", "md", "seed"], columns="cond", values="f1_macro").reset_index()
    fused = piv[piv.model.isin(["concat", "late", "gated"])].copy()
    fused["phi_img"] = 0.5 * ((fused.img_only - fused.none) + (fused.full - fused.txt_only))
    fused["phi_txt"] = 0.5 * ((fused.txt_only - fused.none) + (fused.full - fused.img_only))
    uni = full[full.model.isin(["img", "txt"])].groupby(["task", "model"]).f1_macro.mean().unstack()
    rows = []
    for (task, enc, model, mdp), grp in fused.groupby(["task", "enc", "model", "md"]):
        u_img = uni.loc[task, "img"] if task in uni.index else float("nan")
        u_txt = full[(full.model == "txt") & (full.task == task) & (full.enc == enc)].f1_macro.mean()
        rows.append(dict(task=task, enc=enc, model=model, md=mdp,
                         name=model + ("+MD" if mdp > 0 else ""),
                         full=ms(grp.full), img_only=ms(grp.img_only), txt_only=ms(grp.txt_only),
                         phi_img=f"{100*grp.phi_img.mean():.1f}", phi_txt=f"{100*grp.phi_txt.mean():.1f}",
                         share_img=f"{100*grp.phi_img.mean()/(grp.phi_img.mean()+grp.phi_txt.mean()):.0f}%",
                         gain_vs_best_uni=f"{100*(grp.full.mean()-max(u_img, u_txt)):+.1f}"))
    t2 = pd.DataFrame(rows)
    t2 = t2.iloc[order_key(t2).argsort(kind="stable")]
    t2.to_csv(f"{a.out}/t2_contribution.csv", index=False)
    md += ["## T2. Modality contribution (macro-F1 %, test-time masking; Shapley values in F1 points)", "",
           to_md(t2[["task", "enc", "name", "full", "img_only", "txt_only", "phi_img", "phi_txt",
                     "share_img", "gain_vs_best_uni"]]), ""]

    # Shapley figure (MD models, mclip)
    sh = fused[(fused.md > 0) & (fused.enc == "mclip")].groupby(["task", "model"])[["phi_img", "phi_txt"]].mean()
    if len(sh):
        fig, ax = plt.subplots(figsize=(9, 3.4))
        labels = [f"{t}\n{m}" for t, m in sh.index]
        ax.bar(range(len(sh)), 100 * sh.phi_img, label="image", color="#3b6ea5")
        ax.bar(range(len(sh)), 100 * sh.phi_txt, bottom=100 * sh.phi_img, label="text", color="#e3a03a")
        ax.set_xticks(range(len(sh)), labels, fontsize=7)
        ax.set_ylabel("Shapley value (macro-F1 pts)")
        ax.legend(frameon=False)
        ax.set_title("Contribution of each modality (models trained with modality dropout)", fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{figs}/shapley.png", dpi=200)
        plt.close(fig)

    # ---- T3 robustness
    rob = e1[e1.cond.str.contains("@") | (e1.cond == "full") | e1.cond.isin(["img_only", "txt_only"])].copy()
    rob = rob[rob.model.isin(["concat", "late", "gated"]) & (rob.enc == "mclip")]

    def rate(c):
        if c == "full":
            return 0.0
        if c in ("img_only", "txt_only"):
            return 1.0
        return float(c.split("@")[1])

    for kind, other in (("txt", "img_only"), ("img", "txt_only")):
        sub = rob[rob.cond.str.startswith(f"miss_{kind}") | rob.cond.isin(["full", other])].copy()
        sub["rate"] = sub.cond.map(rate)
        curves = sub.groupby(["task", "name", "rate"]).f1_macro.mean().reset_index()
        tasks = [t for t in TASK_ORDER if t in set(curves.task)]
        fig, axes = plt.subplots(1, len(tasks), figsize=(3.3 * len(tasks), 3), squeeze=False)
        for ax, t in zip(axes[0], tasks):
            for nm, c in curves[curves.task == t].groupby("name"):
                ax.plot(c.rate, 100 * c.f1_macro, marker="o", ms=3,
                        ls="--" if "+MD" not in nm else "-", label=nm)
            ax.set_title(t, fontsize=9)
            ax.set_xlabel(f"fraction of test samples missing {kind}")
            ax.set_ylabel("macro-F1 (%)")
        axes[0][0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(f"{figs}/missing_{kind}.png", dpi=200)
        plt.close(fig)
    t3 = rob.groupby(["task", "name", "cond"]).f1_macro.mean().unstack()
    keep = [c for c in ["full", "miss_txt@0.5", "txt_only", "miss_img@0.5", "img_only",
                        "noise_txt@1.0", "noise_img@1.0"] if c in t3.columns]
    t3 = (100 * t3[keep]).round(1).reset_index()
    t3.to_csv(f"{a.out}/t3_robustness.csv", index=False)
    md += ["## T3. Robustness (mclip, macro-F1 %, mean over seeds). `txt_only` = image missing for all samples, `img_only` = text missing for all.", "",
           to_md(t3), ""]

    # ---- T4 Turkish
    e4 = df[(df.exp == "E4") & (df.cond == "full")]
    if len(e4):
        ref = full[full.model != "img"].assign(train_lang="en", test_lang="en")
        t4 = pd.concat([ref, e4])
        t4["setting"] = t4.train_lang + "→" + t4.test_lang
        t4 = t4.groupby(["task", "enc", "name", "setting"]).f1_macro.agg(ms).unstack().reset_index()
        t4.to_csv(f"{a.out}/t4_turkish.csv", index=False)
        md += ["## T4. Turkish (machine-translated tweets), macro-F1 %", "", to_md(t4), ""]

    # ---- T5 earthquakes
    e5 = df[(df.exp == "E5") & (df.cond == "full")]
    if len(e5):
        t5 = e5.groupby(["task", "enc", "name", "split"]).f1_macro.agg(ms).unstack().reset_index()
        t5.to_csv(f"{a.out}/t5_earthquake.csv", index=False)
        md += ["## T5. Earthquake generalisation, macro-F1 % (unseen = both earthquakes removed from training)", "",
               to_md(t5), ""]

    open(f"{a.out}/tables.md", "w").write("\n".join(md))
    print(f"wrote {a.out}/tables.md")


if __name__ == "__main__":
    main()
