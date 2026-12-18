"""B-Free (Guillaro et al., CVPR 2025) - fully/partially AI-generated image detector.

DINOv2-reg4 ViT-B trained on semantically aligned real/fake pairs
(self-conditioned SD reconstructions + inpainting) with heavy social-media
style augmentation. Works on the whole image (no face crop), so it covers
text-to-image, inpainting and local edits, not only faces.

Licence: GRIP-UNINA, non-profit / informational use only (see
third_party/bfree/LICENSE.txt). Check this before operational use.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision.transforms import Compose

from .base import WEIGHTS_DIR, Detector, file_sha256


class BFreeDetector(Detector):
    name = "bfree_dino2reg4"
    modality = "image"
    paper = "Guillaro et al., A Bias-Free Training Paradigm for More General AI-generated Image Detection, CVPR 2025"
    licence = "GRIP-UNINA non-profit licence"

    def __init__(self, device=None, model_name="BFREE_dino2reg4", weights_dir=WEIGHTS_DIR):
        super().__init__(device)
        self.model_name = model_name
        self.weights_dir = weights_dir

    def load(self):
        from third_party.bfree.networks import get_network, load_weights
        from third_party.bfree.utils.normalization import get_list_norm

        with open(os.path.join(self.weights_dir, self.model_name, "config.yaml")) as f:
            cfg = yaml.safe_load(f)
        self.weights_path = os.path.join(self.weights_dir, self.model_name, cfg["weights_file"])
        self.weights_sha256 = file_sha256(self.weights_path)
        self.model = load_weights(get_network(cfg["arch"]), self.weights_path).to(self.device).eval()
        self.transform = Compose(get_list_norm(cfg["norm_type"]))

    @torch.no_grad()
    def score_image(self, rgb: np.ndarray | Image.Image) -> float:
        """Return logit (higher = more likely AI-generated). Full resolution, no resize:
        resizing would destroy the very traces the detector relies on."""
        self.ensure_loaded()
        img = rgb if isinstance(rgb, Image.Image) else Image.fromarray(rgb)
        x = self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)
        out = self.model(x).float().cpu().numpy()
        if out.shape[1] == 1:
            return float(out[0, 0])
        return float(out[0, 1] - out[0, 0])
