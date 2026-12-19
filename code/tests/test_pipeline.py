import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import clean_tweet  # noqa: E402
from src.models import build  # noqa: E402
from src.train import sample_masks  # noqa: E402


def test_clean_tweet():
    assert clean_tweet("RT @abc: Help #Harvey https://t.co/x  now") == "@user: Help Harvey now"


def test_masks_never_drop_both():
    mi, mt = sample_masks(10000, 0.3, np.random.default_rng(0))
    assert ((mi + mt) >= 1).all()
    assert abs((1 - mi).mean() - 0.3) < 0.02 and abs((1 - mt).mean() - 0.3) < 0.02


def test_late_fusion_ignores_missing_modality():
    m = build("late", 8, 6, 3).eval()
    xi, xt = torch.randn(4, 8), torch.randn(4, 6)
    one, zero = torch.ones(4), torch.zeros(4)
    a = m(xi, xt, one, zero)
    b = m(xi, xt * 100, one, zero)
    assert torch.allclose(a, b)


def test_shapes_all_models():
    for name in ("img", "txt", "concat", "late", "gated"):
        m = build(name, 8, 6, 3)
        out = m(torch.randn(5, 8), torch.randn(5, 6), torch.ones(5), torch.ones(5))
        assert out.shape == (5, 3)


def test_end_to_end_synthetic():
    with tempfile.TemporaryDirectory() as d:
        feat = os.path.join(d, "f")
        subprocess.check_call([sys.executable, os.path.join(ROOT, "tests/make_synthetic.py"), feat])
        out = os.path.join(d, "runs.jsonl")
        subprocess.check_call([sys.executable, os.path.join(ROOT, "src/run_experiments.py"),
                               "--features", feat, "--out", out, "--seeds", "1",
                               "--tasks", "informative,humanitarian"])
        rows = [json.loads(line) for line in open(out)]
        assert {r["exp"] for r in rows} == {"E1", "E4", "E5"}
        full = {(r["task"], r["model"], r["md"]): r["acc"] for r in rows
                if r["exp"] == "E1" and r["cond"] == "full" and r["enc"] == "mclip"}
        # both modalities carry signal in the synthetic data, so fusion should beat each one
        assert full[("informative", "concat", 0.0)] >= max(full[("informative", "img", 0.0)],
                                                           full[("informative", "txt", 0.0)]) - 0.03
        an = os.path.join(d, "an")
        subprocess.check_call([sys.executable, os.path.join(ROOT, "src/analyze.py"),
                               "--runs", out, "--out", an])
        assert os.path.exists(os.path.join(an, "tables.md"))
