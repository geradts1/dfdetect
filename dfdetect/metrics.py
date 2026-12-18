"""Forensic evaluation metrics. Labels: 1 = fake (H_p: manipulated), 0 = real.
Scores: higher = more fake. LR inputs are natural-log LR unless stated."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, roc_curve


def eer(y, s) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def tpr_at_fpr(y, s, fpr_target=0.01) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))


def cllr(y, ln_lr) -> float:
    """Log-likelihood-ratio cost (Brümmer). 0 = perfect, 1 = uninformative."""
    y, l = np.asarray(y), np.asarray(ln_lr, dtype=float)
    lp, ld = l[y == 1], l[y == 0]
    c = np.mean(np.logaddexp(0, -lp)) + np.mean(np.logaddexp(0, ld))
    return float(c / (2 * np.log(2)))


def pav_ln_lr(y, s) -> np.ndarray:
    """Optimal (oracle) monotone calibration of scores via PAV -> ln LR."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    p = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6).fit(s, y).predict(s)
    prior = np.log(y.mean() / (1 - y.mean()))
    return np.log(p / (1 - p)) - prior


def min_cllr(y, s) -> float:
    return cllr(y, pav_ln_lr(y, s))


def ece(y, p, bins=15) -> float:
    y, p = np.asarray(y), np.asarray(p)
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b) if b < 1 else (p >= a) & (p <= b)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def report(y, s, ln_lr=None) -> dict:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    out = {
        "n_fake": int(y.sum()),
        "n_real": int((1 - y).sum()),
        "AUC": float(roc_auc_score(y, s)),
        "EER": eer(y, s),
        "TPR@FPR=1%": tpr_at_fpr(y, s, 0.01),
        "TPR@FPR=5%": tpr_at_fpr(y, s, 0.05),
        "minCllr": min_cllr(y, s),
    }
    if ln_lr is not None:
        out["Cllr"] = cllr(y, ln_lr)
        out["Cllr_cal"] = out["Cllr"] - out["minCllr"]
    return out
