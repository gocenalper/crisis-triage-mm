"""Draws the README charts (light and dark) from results/. Usage: readme_figures.py <results dir> <out dir>"""
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R, O = sys.argv[1:3]
TASKS = ["informative", "humanitarian", "damage"]
FUSED = ["concat", "late", "gated"]
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e6e6e6", s=["#257de0", "#f47230", "#00b894"]),
    "dark": dict(bg="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#2a2f37", s=["#338ced", "#e76624", "#00a888"]),
}
d = pd.read_json(f"{R}/runs.jsonl", lines=True)
d["md"] = d.md.round(1)
e = d[(d.exp == "E1") & (d.enc == "mclip")]


def style(ax, t):
    ax.set_facecolor(t["bg"])
    ax.grid(axis="y", color=t["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=t["ink2"], length=0, labelsize=10)
    for k, s in ax.spines.items():
        s.set_visible(k == "bottom")
        s.set_color(t["grid"])


for mode, t in THEMES.items():
    full = e[e.cond == "full"]
    fig, ax = plt.subplots(figsize=(9, 3.9), facecolor=t["bg"])
    style(ax, t)
    for j, (lbl, models) in enumerate((("Image only", ["img"]), ("Text only", ["txt"]), ("Image + text (mean of 6 fusion settings)", FUSED))):
        v = [100 * full[(full.task == k) & full.model.isin(models)].f1_macro.mean() for k in TASKS]
        x = [i + (j - 1) * 0.23 for i in range(3)]
        ax.bar(x, v, 0.21, color=t["s"][j], label=lbl)
        for a, b in zip(x, v):
            ax.text(a, b + 1.2, f"{b:.1f}", ha="center", color=t["ink"], fontsize=10)
    ax.set_xticks(range(3), [k.capitalize() for k in TASKS], color=t["ink"], fontsize=11)
    ax.set_ylim(0, 90)
    ax.set_ylabel("Test macro-F1 (%)", color=t["ink2"])
    ax.legend(frameon=False, labelcolor=t["ink"], ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(f"{O}/results_{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)

    rates = {"full": 0, "miss_img@0.25": 25, "miss_img@0.5": 50, "miss_img@0.75": 75, "txt_only": 100}
    r = e[e.model.isin(FUSED) & e.cond.isin(rates)]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5), facecolor=t["bg"])
    for ax, k in zip(axes, TASKS):
        style(ax, t)
        for j, (md, lbl) in enumerate(((0.3, "With modality dropout"), (0.0, "Without"))):
            c = r[(r.task == k) & (r.md == md)].groupby("cond").f1_macro.mean().mul(100)
            c.index = [rates[i] for i in c.index]
            c = c.sort_index()
            ax.plot(c.index, c.values, color=t["s"][j], lw=2, marker="o", ms=7, mec=t["bg"], mew=1.5, label=lbl)
            ax.annotate(f"{c.iloc[-1]:.1f}", (100, c.iloc[-1]), xytext=(0, 8 if md else -17),
                        textcoords="offset points", ha="center", color=t["ink"], fontsize=10)
        ax.set_title(k.capitalize(), color=t["ink"], fontsize=11)
        ax.set_xticks([0, 50, 100])
        ax.margins(x=0.12, y=0.2)
        ax.set_xlabel("Posts without an image (%)", color=t["ink2"])
    axes[0].set_ylabel("Macro-F1 (%)", color=t["ink2"])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, labelcolor=t["ink"], ncols=2, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(f"{O}/missing_images_{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)
