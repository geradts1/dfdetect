"""Score -> likelihood-ratio calibration and multi-detector fusion.

Design (in line with ENFSI guideline for evaluative reporting):
  * Each detector's aggregate score is a feature. A per-modality logistic
    regression (linear fusion + calibration in one step, as in FoCal/Brümmer)
    is trained on a *case-relevant* reference set with known ground truth.
  * Output is ln LR = posterior log-odds minus training prior log-odds, so the
    LR does not depend on the real/fake ratio of the reference set.
  * LRs are bounded (default |log10 LR| <= 4) - the reference set size limits
    how strong a calibrated LR can honestly be (cf. ELUB idea).
  * Without a fitted calibration file NO LR is reported - only raw scores.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.linear_model import LogisticRegression


class Fuser:
    def __init__(self, features: list[str], C: float = 1.0, max_abs_log10_lr: float = 4.0):
        self.features, self.C, self.cap = features, C, max_abs_log10_lr
        self.coef = None
        self.intercept = None
        self.mu = None
        self.sd = None
        self.prior_logodds = None
        self.meta: dict = {}

    def fit(self, X: np.ndarray, y: np.ndarray, meta: dict | None = None):
        y = np.asarray(y).astype(int)
        X = np.asarray(X, dtype=float)
        # standardise so that L2 regularisation treats dB, mHz and logits alike
        self.mu, self.sd = X.mean(0).tolist(), (X.std(0) + 1e-9).tolist()
        Xs = (X - self.mu) / self.sd
        # class_weight balanced => fitted log-odds already ~ prior-free
        lr = LogisticRegression(C=self.C, class_weight="balanced", max_iter=1000).fit(Xs, y)
        self.coef, self.intercept = lr.coef_[0].tolist(), float(lr.intercept_[0])
        self.prior_logodds = 0.0
        n = len(y)
        # bound: roughly no stronger than 1/n_min evidence can support
        n_min = min(int(y.sum()), int((1 - y).sum()))
        self.cap = float(min(self.cap, np.log10(max(n_min, 10))))
        self.meta = {"n": n, "n_fake": int(y.sum()), "n_real": int(n - y.sum()), **(meta or {})}
        return self

    def ln_lr(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=float) - np.asarray(self.mu)) / np.asarray(self.sd)
        z = Xs @ np.asarray(self.coef) + self.intercept - self.prior_logodds
        cap = self.cap * np.log(10)
        return np.clip(z, -cap, cap)

    def to_dict(self):
        return {"features": self.features, "coef": self.coef, "intercept": self.intercept, "mu": self.mu, "sd": self.sd,
                "prior_logodds": self.prior_logodds, "cap_log10": self.cap, "meta": self.meta}

    @classmethod
    def from_dict(cls, d):
        f = cls(d["features"])
        f.coef, f.intercept, f.prior_logodds, f.cap, f.meta = d["coef"], d["intercept"], d["prior_logodds"], d["cap_log10"], d.get("meta", {})
        f.mu = d.get("mu", [0.0] * len(f.features))
        f.sd = d.get("sd", [1.0] * len(f.features))
        return f


class CalibrationSet:
    """Collection of fusers keyed by the exact feature subset available
    (e.g. a video without faces uses a fuser without the face feature)."""

    def __init__(self, fusers: dict[str, Fuser] | None = None):
        self.fusers = fusers or {}

    @staticmethod
    def key(features) -> str:
        return "+".join(sorted(features))

    def get(self, available: dict[str, float], condition: str | None = None):
        """Largest stored feature subset that is fully available. If fusers were fitted per acoustic
        condition (calibrate --by-condition), a fuser for the same condition is preferred; otherwise the
        condition-agnostic fuser is used."""
        feats = sorted(k for k, v in available.items() if v is not None and np.isfinite(v))

        def best_of(pool):
            best = None
            for f in pool:
                if set(f.features) <= set(feats) and (best is None or len(f.features) > len(best.features)):
                    best = f
            return best

        if condition:
            f = best_of([f for f in self.fusers.values() if f.meta.get("condition") == condition])
            if f is not None:
                return f
        return best_of([f for f in self.fusers.values() if "condition" not in f.meta])

    def save(self, path):
        with open(path, "w") as fh:
            json.dump({k: f.to_dict() for k, f in self.fusers.items()}, fh, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        return cls({k: Fuser.from_dict(v) for k, v in d.items()})


def verbal_scale(log10_lr: float) -> str:
    """NFI/ENFSI-style verbal equivalent (support for H_p = manipulated vs H_d = authentic)."""
    a = abs(log10_lr)
    hyp = "manipulatie/synthese (Hp)" if log10_lr > 0 else "authenticiteit (Hd)"
    if a < 0.3:
        return "geen onderscheidend vermogen (LR ~ 1)"
    for lim, word in [(1, "zwak"), (2, "matig"), (3, "matig sterk"), (4, "sterk"), (6, "zeer sterk")]:
        if a < lim:
            return f"{word} steunbewijs voor {hyp}"
    return f"extreem sterk steunbewijs voor {hyp}"
