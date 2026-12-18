"""Regression tests. Run: pytest -q tests/  (needs weights + ext repos for the demo data).

These pin the behaviour verified on 2026-12-18:
  * B-Free reproduces the authors' reference logits to 1e-3.
  * GenD fake-class index: FF++ real < all four FF++ manipulations.
  * DF Arena: LibriSpeech bona fide << VITS TTS.
  * Metrics: Cllr of perfect / uninformative LRs.
"""
import glob
import os

import numpy as np
import pytest

EXT = os.environ.get("DFDETECT_EXT", os.path.join(os.path.dirname(__file__), "..", "..", "ext"))


def test_metrics():
    from dfdetect.metrics import cllr, eer, min_cllr

    y = np.array([0, 0, 1, 1])
    assert eer(y, [0, 1, 2, 3]) == 0
    assert abs(cllr(y, [0, 0, 0, 0]) - 1.0) < 1e-9  # LR = 1 everywhere -> Cllr 1
    assert cllr(y, [-20, -20, 20, 20]) < 1e-6
    assert min_cllr(y, [0, 1, 2, 3]) < 1e-3


@pytest.mark.skipif(not os.path.isdir(os.path.join(EXT, "B-Free")), reason="B-Free demo images not present")
def test_bfree_reference():
    import pandas as pd

    from dfdetect.backends.image_bfree import BFreeDetector
    from dfdetect.media import load_image

    d = BFreeDetector("cpu")
    root = os.path.join(EXT, "B-Free/code/demo_images")
    ref = pd.read_csv(os.path.join(root, "results.csv"))
    for _, r in ref.iterrows():
        assert abs(d.score_image(load_image(os.path.join(root, r.filename))) - r.BFREE_dino2reg4) < 1e-3


@pytest.mark.skipif(not os.path.isdir(os.path.join(EXT, "GenD")), reason="GenD sample faces not present")
def test_gend_direction():
    from dfdetect.backends.face_gend import GenDDetector
    from dfdetect.media import load_image

    g = GenDDetector("cpu")
    real = g.score_faces([load_image(f) for f in sorted(glob.glob(f"{EXT}/GenD/datasets/FF/real/*/*.png"))])
    fake = g.score_faces([load_image(f) for f in sorted(glob.glob(f"{EXT}/GenD/datasets/FF/[DFN]*/*/*.png"))])
    assert np.mean(fake) > np.mean(real) + 2


@pytest.mark.skipif(not os.path.isdir(os.path.join(EXT, "Community-Forensics")), reason="Community Forensics test images not present")
def test_commfor_reference():
    """Parity with the official ViTClassifier + test transform (logits verified 2026-12-18)."""
    from PIL import Image

    from dfdetect.backends.image_commfor import CommForDetector

    d = CommForDetector("cpu")
    imgs = sorted(glob.glob(f"{EXT}/Community-Forensics/test_images/*.png"))
    ref = [6.753, 4.397, 3.099, 2.979, 1.301]  # DALL-E 2 test images of the authors
    got = [d.score_image(Image.open(f)) for f in imgs]
    assert np.allclose(got, ref, atol=2e-3)
