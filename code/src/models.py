"""Fusion heads on top of frozen embeddings.

Every model takes (xi, xt, mi, mt): image / text features (already
standardised, so a zero vector equals the training mean) and float masks
(1 = modality present). Missing modalities are fed as zeros.
"""
from __future__ import annotations

import torch
from torch import nn


def mlp(d_in, d_hid, d_out, p):
    return nn.Sequential(nn.Linear(d_in, d_hid), nn.GELU(), nn.Dropout(p),
                         nn.Linear(d_hid, d_out))


class Unimodal(nn.Module):
    def __init__(self, which, d_img, d_txt, n_cls, hid=256, p=0.3):
        super().__init__()
        self.which = which
        self.net = mlp(d_img if which == "img" else d_txt, hid, n_cls, p)

    def forward(self, xi, xt, mi, mt):
        x = xi * mi[:, None] if self.which == "img" else xt * mt[:, None]
        return self.net(x)


class Concat(nn.Module):
    """Early (feature-level) fusion."""

    def __init__(self, d_img, d_txt, n_cls, hid=256, p=0.3):
        super().__init__()
        self.net = mlp(d_img + d_txt, hid, n_cls, p)

    def forward(self, xi, xt, mi, mt):
        return self.net(torch.cat([xi * mi[:, None], xt * mt[:, None]], 1))


class Late(nn.Module):
    """Decision-level fusion: mean of per-modality log-probabilities over the
    modalities that are present (a missing one is simply left out)."""

    def __init__(self, d_img, d_txt, n_cls, hid=256, p=0.3):
        super().__init__()
        self.hi = mlp(d_img, hid, n_cls, p)
        self.ht = mlp(d_txt, hid, n_cls, p)

    def forward(self, xi, xt, mi, mt):
        li = torch.log_softmax(self.hi(xi), 1)
        lt = torch.log_softmax(self.ht(xt), 1)
        w = torch.stack([mi, mt], 1)
        w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
        out = w[:, :1] * li + w[:, 1:] * lt
        # both missing -> uniform prediction
        return torch.where((w.sum(1, keepdim=True) == 0), torch.zeros_like(out), out)


class Gated(nn.Module):
    """Gated multimodal unit (Arevalo et al., 2017): a per-dimension gate
    computed from both inputs mixes the two projected modalities."""

    def __init__(self, d_img, d_txt, n_cls, hid=256, p=0.3):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(d_img, hid), nn.Tanh())
        self.pt = nn.Sequential(nn.Linear(d_txt, hid), nn.Tanh())
        self.gate = nn.Linear(d_img + d_txt, hid)
        self.cls = nn.Sequential(nn.Dropout(p), nn.Linear(hid, n_cls))
        self.last_gate = None

    def forward(self, xi, xt, mi, mt):
        xi, xt = xi * mi[:, None], xt * mt[:, None]
        g = torch.sigmoid(self.gate(torch.cat([xi, xt], 1)))
        self.last_gate = g.detach()
        return self.cls(g * self.pi(xi) + (1 - g) * self.pt(xt))


MODELS = {"img": "img", "txt": "txt", "concat": Concat, "late": Late, "gated": Gated}


def build(name, d_img, d_txt, n_cls, **kw):
    if name in ("img", "txt"):
        return Unimodal(name, d_img, d_txt, n_cls, **kw)
    return MODELS[name](d_img, d_txt, n_cls, **kw)
