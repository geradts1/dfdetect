"""Analysis of robust_eval.py outputs: original vs fine-tuned DF Arena, per condition.

1. Discrimination per condition: AUC (bootstrap 95% CI), EER, and the paired AUC difference (fine-tuned minus
   original) with a bootstrap CI over files; error rates at the raw threshold score > 0.
2. Calibration (likelihood ratios), 5-fold cross-validation repeated 20x, stratified by label and fake system:
   calibration data = the training folds under the *seen* conditions only (the ones resembling the fine-tuning
   augmentation); evaluated on the held-out fold under every condition, including the never-seen ones.
     global   one logistic calibration over all seen conditions pooled
     routed   one calibration per acoustic condition group (clean / telephone / noisy / telephone+noisy),
              the group detected automatically from the audio itself (dfdetect.analyze.audio_conditions)
     exact    a calibration fitted on exactly the same condition (needs reference recordings under that
              condition; with fewer items per fit than the pooled calibrations)
   Metrics: Cllr (lower is better; 1 = no information) and minCllr (discrimination only).
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, __file__.rsplit("/", 2)[0])
from dfdetect.analyze import condition_group  # noqa: E402
from dfdetect.metrics import cllr, eer, min_cllr  # noqa: E402

SEEN = ["orig", "gsm", "mulaw", "opus_8k", "opus_24k", "mp3_32k", "aac_48k", "noise_20dB", "noise_10dB", "noise_5dB",
        "reverb_0.3", "reverb_0.8", "noise_reverb_gsm"]
UNSEEN = ["speex_8k", "g722", "g726", "resample_8k", "packet_loss_5pct", "clipping", "opus_then_mp3",
          "noise_white_10dB_g726"]


def boot_auc(y, a, b=None, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, a = np.asarray(y), np.asarray(a)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    va, vb = [], []
    for _ in range(n):
        idx = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        va.append(roc_auc_score(y[idx], a[idx]))
        if b is not None:
            vb.append(roc_auc_score(y[idx], b[idx]))
    if b is None:
        return np.percentile(va, [2.5, 97.5]), None, None
    return (np.percentile(va, [2.5, 97.5]), np.percentile(vb, [2.5, 97.5]),
            np.percentile(np.array(vb) - np.array(va), [2.5, 97.5]))


def discrimination(base, rob, conds):
    rows = []
    m = base.merge(rob, on=["path", "label", "system"], suffixes=("_b", "_r"))
    for c in conds:
        d = m.dropna(subset=[f"{c}_b", f"{c}_r"])
        y, sb, sr = d.label.values, d[f"{c}_b"].values, d[f"{c}_r"].values
        (lo_b, hi_b), (lo_r, hi_r), (lo_d, hi_d) = boot_auc(y, sb, sr)
        rows.append({"condition": c, "seen": c in SEEN, "n": len(d),
                     "AUC_orig": roc_auc_score(y, sb), "AUC_orig_lo": lo_b, "AUC_orig_hi": hi_b,
                     "AUC_ft": roc_auc_score(y, sr), "AUC_ft_lo": lo_r, "AUC_ft_hi": hi_r,
                     "dAUC_lo": lo_d, "dAUC_hi": hi_d, "EER_orig": eer(y, sb), "EER_ft": eer(y, sr),
                     "real_as_fake_orig": float((sb[y == 0] > 0).mean()), "real_as_fake_ft": float((sr[y == 0] > 0).mean()),
                     "fake_detected_orig": float((sb[y == 1] > 0).mean()), "fake_detected_ft": float((sr[y == 1] > 0).mean())})
    return pd.DataFrame(rows)


def _fit(s, y):
    s = np.asarray(s, float).reshape(-1, 1)
    mu, sd = s.mean(), s.std() + 1e-9
    lr = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000).fit((s - mu) / sd, y)
    n_min = min(int(np.sum(y)), int(np.sum(1 - np.asarray(y))))
    cap = np.log(10) * min(4.0, np.log10(max(n_min, 10)))
    return lambda t: np.clip(((np.asarray(t, float) - mu) / sd) * lr.coef_[0, 0] + lr.intercept_[0], -cap, cap)


def long_format(df, conds):
    out = []
    for c in conds:
        if c not in df:
            continue
        t = df[["path", "label", "system", c, f"tel_{c}", f"snr_{c}"]].dropna(subset=[c]).copy()
        t.columns = ["path", "label", "system", "score", "tel", "snr"]
        t["condition"] = c
        t["group"] = [condition_group({"telephone_band": bool(a), "noisy": b < 28}) for a, b in zip(t.tel, t.snr)]
        out.append(t)
    return pd.concat(out, ignore_index=True)


def calibration_cv(df, conds, reps=20, k=5, seed=0):
    L = long_format(df, conds)
    files = df[["path", "label", "system"]].drop_duplicates().reset_index(drop=True)
    res = []
    for rep in range(reps):
        rng = np.random.default_rng(seed + rep)
        fold = np.empty(len(files), int)
        for _, g in files.groupby("system"):  # stratify by fake system (and reals)
            idx = rng.permutation(g.index.values)
            fold[idx] = np.arange(len(idx)) % k
        fmap = dict(zip(files.path, fold))
        L["fold"] = L.path.map(fmap)
        for f in range(k):
            tr = L[(L.fold != f) & L.condition.isin(SEEN)]
            te = L[L.fold == f].copy()
            g_all = _fit(tr.score, tr.label)
            te["ln_global"] = g_all(te.score)
            te["ln_routed"] = te["ln_global"]
            for grp, tg in tr.groupby("group"):
                if tg.label.nunique() == 2 and tg.label.value_counts().min() >= 10:
                    m = te.group == grp
                    te.loc[m, "ln_routed"] = _fit(tg.score, tg.label)(te.loc[m, "score"])
            te["ln_exact"] = np.nan
            for c, tc in L[L.fold != f].groupby("condition"):
                m = te.condition == c
                te.loc[m, "ln_exact"] = _fit(tc.score, tc.label)(te.loc[m, "score"])
            te["rep"] = rep
            res.append(te)
    R = pd.concat(res, ignore_index=True)
    rows = []
    for c, d in R.groupby("condition"):
        r = {"condition": c, "seen": c in SEEN,
             "group_detected": d.groupby("group").size().idxmax(),
             "minCllr": np.mean([min_cllr(x.label, x.score) for _, x in d.groupby("rep")])}
        for m in ["global", "routed", "exact"]:
            r[f"Cllr_{m}"] = np.mean([cllr(x.label, x[f"ln_{m}"]) for _, x in d.groupby("rep")])
        rows.append(r)
    pooled = {}
    for part, sel in [("seen", R.condition.isin(SEEN)), ("unseen", R.condition.isin(UNSEEN))]:
        d = R[sel]
        pooled[part] = {m: float(np.mean([cllr(x.label, x[f"ln_{m}"]) for _, x in d.groupby("rep")]))
                        for m in ["global", "routed", "exact"]}
    return pd.DataFrame(rows), pooled
