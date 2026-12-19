"""Writes the LaTeX tables of the report straight from the result files (no hand-copied numbers).
Usage: build_report_tables.py <results dir> <out dir>"""
import sys

import pandas as pd

R, O = sys.argv[1:3]
T = ["informative", "humanitarian", "damage"]
M = [("img", 0.0), ("txt", 0.0)] + [(m, d) for m in ("concat", "late", "gated") for d in (0.0, 0.3)]
TR = {"img": "Image only", "txt": "Text only", "concat": "Concat", "late": "Late", "gated": "Gated"}
name = lambda m, d: TR[m] + (" + MD" if d else "")  # noqa: E731
d = pd.read_json(f"{R}/runs.jsonl", lines=True)
d["md"] = d.md.round(1)
ms = lambda s: f"{100*s.mean():.1f} $\\pm$ {100*s.std(ddof=0):.1f}" if len(s) else "--"  # noqa: E731


def write(fn, spec, head, rows):
    body = "\n".join(r if isinstance(r, str) else " & ".join(r) + r" \\" for r in rows)
    open(f"{O}/{fn}.tex", "w").write(
        f"\\begin{{tabular}}{{{spec}}}\\toprule\n" + " & ".join(head) + " \\\\ \\midrule\n" + body + "\n\\bottomrule\\end{tabular}\n")


full = d[(d.exp == "E1") & (d.cond == "full")]
rows = []
for enc in ("mclip", "mpnet"):
    for m, k in M:
        if m == "img" and enc == "mpnet":
            continue
        x = full[(full.enc == enc) & (full.model == m) & (full.md == k)]
        rows.append([name(m, k), "--" if m == "img" else enc] + [ms(x[x.task == t].f1_macro) for t in T]
                    + [f"{100*x[x.task == t].acc.mean():.1f}" for t in T])
    if enc == "mclip":
        rows.append("\\midrule")
write("t1", "llcccccc", ["Model", "Text enc.", "F1 inf.", "F1 hum.", "F1 dam.", "Acc inf.", "Acc hum.", "Acc dam."], rows)

e = d[(d.exp == "E1") & (d.enc == "mclip") & d.model.isin(["concat", "late", "gated"])]
piv = e[e.cond.isin(["full", "img_only", "txt_only", "none"])].pivot_table(
    index=["task", "model", "md", "seed"], columns="cond", values="f1_macro").reset_index()
piv["pi"] = 50 * ((piv.img_only - piv.none) + (piv.full - piv.txt_only))
piv["pt"] = 50 * ((piv.txt_only - piv.none) + (piv.full - piv.img_only))
rows = []
for t in T:
    for m, k in M[2:]:
        x = piv[(piv.task == t) & (piv.model == m) & (piv.md == k)]
        pi, pt = x.pi.mean(), x.pt.mean()
        rows.append([t, name(m, k)] + [f"{100*x[c].mean():.1f}" for c in ("full", "img_only", "txt_only", "none")]
                    + [f"{pi:.1f}", f"{pt:.1f}", f"{100*pi/(pi+pt):.0f}\\%"])
    rows.append("\\midrule" if t != T[-1] else "")
write("t2", "llccccccc", ["Task", "Model", "Full", "Image", "Text", "Neither", "$\\phi$ image", "$\\phi$ text", "Image share"], rows)

conds = ["full", "miss_img@0.5", "txt_only", "miss_txt@0.5", "img_only", "noise_img@2.0", "noise_txt@2.0"]
rows = []
for t in T:
    for m, k in M[2:]:
        x = e[(e.task == t) & (e.model == m) & (e.md == k)]
        rows.append([t, name(m, k)] + [f"{100*x[x.cond == c].f1_macro.mean():.1f}" for c in conds])
    rows.append("\\midrule" if t != T[-1] else "")
write("t3", "llccccccc", ["Task", "Model", "Full", "Image 50\\%", "No image", "Text 50\\%", "No text", "Image noise", "Text noise"], rows)

l = pd.concat([full[full.model != "img"], d[(d.exp == "E4") & (d.cond == "full")]])  # noqa: E741
l["s"] = l.train_lang.fillna("en") + l.test_lang.fillna("en")
l["kind"] = (l.model == "txt").map({True: "Text only", False: "Fusion (mean)"})
rows = [[t, en, kd] + [f"{100*l[(l.task == t) & (l.enc == en) & (l.kind == kd) & (l.s == s)].f1_macro.mean():.1f}"
                       for s in ("enen", "entr", "trtr")]
        for t in T for en in ("mclip", "mpnet") for kd in ("Text only", "Fusion (mean)")]
write("t4", "lllccc", ["Task", "Text enc.", "Model", "EN$\\to$EN", "EN$\\to$TR", "TR$\\to$TR"], rows)

q = d[(d.exp == "E5") & (d.cond == "full") & (d.enc == "mclip")]
rows = []
for t in T:
    for lbl, sel in (("Image only", ["img"]), ("Text only", ["txt"]), ("Fusion (mean)", ["concat", "late", "gated"])):
        x = q[(q.task == t) & q.model.isin(sel)]
        g = lambda s, c: f"{100*x[x.split == s][c].mean():.1f}"  # noqa: E731
        rows.append([t, lbl] + [f"{g(s, 'f1_macro')} / {g(s, 'acc')}" for s in
                    ("seen_quake_test", "unseen_quake_test", "unseen_mexico_earthquake", "unseen_iraq_iran_earthquake")])
write("t5", "llcccc", ["Task", "Model", "Seen in training", "Not seen", "Mexico (not seen)", "Iraq/Iran (not seen)"], rows)

g = pd.concat(pd.read_csv(f"{R}/agreed_{t}.csv") for t in T[:2])
g["md"] = g.md.round(1)
rows = [[t, name(m, k)] + [f"{100*x[x.rows == r].acc.mean():.1f} / {100*x[x.rows == r].f1_macro.mean():.1f}" for r in ("all", "agree", "differ")]
        for t in T[:2] for m, k in M for x in [g[(g.task == t) & (g.model == m) & (g.md == k)]]]
write("t6", "llccc", ["Task", "Model", "All rows", "Labels agree", "Labels differ"], rows)

c = pd.read_json(f"{R}/damage_clean.jsonl", lines=True)
c["md"] = c.md.round(1)
rows = []
for enc in ("mclip", "mpnet"):
    for m, k in M:
        if m == "img" and enc == "mpnet":
            continue
        f = lambda z: ms(z[(z.cond == "full") & (z.enc == enc) & (z.model == m) & (z.md == k)].f1_macro)  # noqa: E731
        rows.append([name(m, k), "--" if m == "img" else enc, f(d[(d.exp == "E1") & (d.task == "damage")]), f(c)])
write("t7", "llcc", ["Model", "Text enc.", "Official split", "Without leakage"], rows)
