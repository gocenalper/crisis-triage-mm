"""Summary numbers quoted in the report. Usage: summary_stats.py <results dir>"""
import sys

import pandas as pd

pd.set_option("display.width", 250, "display.max_columns", 50)
R = sys.argv[1]
F = ["concat", "late", "gated"]
d = pd.read_json(f"{R}/runs.jsonl", lines=True)
c = pd.read_json(f"{R}/damage_clean.jsonl", lines=True)
d["md"] = d.md.round(1)  # read_json can return 0.30000000000000004
e = d[d.exp == "E1"]


def gain(x):
    """Seed-matched macro-F1 gain (points) of every fused run over the image-only run."""
    x = x[x.cond == "full"]
    u = x[x.model == "img"][["task", "seed", "f1_macro"]].rename(columns={"f1_macro": "u"})
    y = x[x.model.isin(F)].merge(u, on=["task", "seed"])
    y["gain"] = 100 * (y.f1_macro - y.u)
    g = y.groupby("task").gain
    return pd.DataFrame({"mean": g.mean(), "min": g.min(), "max": g.max(),
                         "n_pos": g.apply(lambda v: int((v > 0).sum())), "n": g.size()}).round(2)


print("fusion - image only, official split\n", gain(e))
print("fusion - image only, damage without leaked tweets\n", gain(c))
a = e[(e.cond == "full") & (e.task == "damage")].f1_macro.mean()
print("damage, mean of all models: official %.1f, clean %.1f" % (100 * a, 100 * c[c.cond == "full"].f1_macro.mean()))

p = e[e.model.isin(F)].pivot_table(index=["task", "enc", "model", "seed", "cond"], columns="md",
                                   values="f1_macro").reset_index()
p["delta"] = 100 * (p[0.3] - p[0.0])
print("modality dropout effect (points, mean over 3 fusions x 2 encoders x 5 seeds)\n",
      p.groupby(["cond", "task"]).delta.mean().unstack().round(2))

f = d[(d.cond == "full") & d.model.isin(F + ["txt"])].copy()
f["kind"] = (f.model == "txt").map({True: "text only", False: "fusion"})
f["setting"] = f.train_lang.fillna("en") + "->" + f.test_lang.fillna("en")
t = f[f.exp.isin(["E1", "E4"])]
print("languages\n", (100 * t.groupby(["task", "kind", "setting"]).f1_macro.mean().unstack()).round(1))
q = f[(f.exp == "E5") & f.split.isin(["seen_quake_test", "unseen_quake_test"])]
print("earthquakes, same test rows\n",
      (100 * q.groupby(["task", "kind", "split"])[["f1_macro", "acc"]].mean().unstack()).round(1))
