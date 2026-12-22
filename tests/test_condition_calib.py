import io
import json
import os

import numpy as np
import pandas as pd
import torch

from dfdetect.analyze import condition_group
from dfdetect.backends.audio_dfarena import load_delta
from dfdetect.calibration import CalibrationSet, Fuser


def test_condition_group():
    assert condition_group({}) == "unknown"
    assert condition_group({"telephone_band": False, "noisy": False}) == "clean"
    assert condition_group({"telephone_band": True, "noisy": False}) == "telephone"
    assert condition_group({"telephone_band": False, "noisy": True}) == "noisy"
    assert condition_group({"telephone_band": True, "noisy": True}) == "telephone+noisy"


def test_get_prefers_condition_specific_fuser():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 1)), np.r_[np.zeros(30), np.ones(30)]
    g = Fuser(["audio.dfarena.mean"]).fit(X, y)
    t = Fuser(["audio.dfarena.mean"]).fit(X, y, meta={"condition": "telephone"})
    cs = CalibrationSet({"a": g, "a@telephone": t})
    feats = {"audio.dfarena.mean": 1.0}
    assert cs.get(feats, condition="telephone") is t
    assert cs.get(feats, condition="noisy") is g
    assert cs.get(feats) is g


def test_load_delta_roundtrip(tmp_path):
    import hashlib
    delta = {"a.weight": torch.randn(3, 3).half(), "b.num_batches_tracked": torch.tensor(5)}
    buf = io.BytesIO(); torch.save(delta, buf); blob = buf.getvalue()
    parts = [blob[i:i + 100] for i in range(0, len(blob), 100)]
    for i, p in enumerate(parts):
        (tmp_path / f"delta.part{i:03d}").write_bytes(p)
    (tmp_path / "manifest.json").write_text(json.dumps({"n_parts": len(parts), "delta_sha256": hashlib.sha256(blob).hexdigest()}))
    d = load_delta(str(tmp_path))
    assert d["a.weight"].dtype == torch.float32 and torch.allclose(d["a.weight"], delta["a.weight"].float())
    assert int(d["b.num_batches_tracked"]) == 5
    (tmp_path / "delta.part000").write_bytes(parts[0][:-1] + b"x")
    try:
        load_delta(str(tmp_path)); assert False, "checksum not checked"
    except ValueError:
        pass


def test_calibrate_by_condition(tmp_path):
    from dfdetect.cli import main
    rng = np.random.default_rng(1)
    rows = []
    for cond, shift in [("clean", 4.0), ("telephone", 1.0)]:
        for y in (0, 1):
            for _ in range(30):
                s = rng.normal(shift * (1 if y else -1) + (2.0 if cond == "telephone" else 0.0), 1.0)
                rows.append({"path": "x", "label": y, "media_type": "audio", "condition": cond, "audio.dfarena.mean": s})
    sc = tmp_path / "scores.csv"; pd.DataFrame(rows).to_csv(sc, index=False)
    cal = tmp_path / "cal.json"
    main(["calibrate", str(sc), "--out", str(cal), "--by-condition", "--min-n", "20"])
    cs = CalibrationSet.load(str(cal))
    conds = sorted(f.meta.get("condition", "all") for f in cs.fusers.values())
    assert conds == ["all", "clean", "telephone"]
    # a telephone real item with a shifted score is judged by the telephone fuser
    ft = cs.get({"audio.dfarena.mean": 1.0}, condition="telephone")
    assert ft.meta["condition"] == "telephone"
    assert ft.ln_lr(np.array([[1.0]]))[0] < cs.get({"audio.dfarena.mean": 1.0}).ln_lr(np.array([[1.0]]))[0]
    main(["evaluate", str(sc), "--calibration", str(cal)])
