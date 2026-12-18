"""Community Forensics (Park & Owens, CVPR 2025) - AI-generated image detector.

ViT-S/16 at 384 px trained on images from ~4,800 different generators (the
largest generator diversity of any public detector), with heavy augmentation.
Official weights: OwensLab/commfor-model-384 (MIT).

Complements B-Free: B-Free looks at full-resolution low-level traces of
diffusion autoencoders; Community Forensics resizes to 440 px / centre-crops
384 px and so relies more on mid-level generator fingerprints. On 2025
generators (FLUX, Imagen 4, Seedream 3) the two behave very differently
(see README validation).
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .base import Detector


class CommForDetector(Detector):
    name = "commfor_vits16_384"
    modality = "image"
    paper = "Park & Owens, Community Forensics: Using Thousands of Generators to Train Fake Image Detectors, CVPR 2025"
    licence = "MIT"

    def __init__(self, device=None, repo_id="OwensLab/commfor-model-384"):
        super().__init__(device)
        self.repo_id = repo_id

    def load(self):
        import os

        import timm
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file

        path = snapshot_download(self.repo_id)
        self.weights_path = f"hf://{self.repo_id}@{os.path.basename(path)}"
        vit = timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1)
        sd = load_file(os.path.join(path, "model.safetensors"))
        sd = {k[len("vit."):] if k.startswith("vit.") else k: v for k, v in sd.items()}
        vit.load_state_dict(sd, strict=True)
        self.model = vit.to(self.device).eval()
        # official test-time transform (dataloader.get_transform, mode="test")
        self.tf = transforms.Compose([
            transforms.Resize(440), transforms.CenterCrop(384), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def score_image(self, rgb: np.ndarray | Image.Image) -> float:
        """Logit, higher = more likely AI-generated."""
        self.ensure_loaded()
        img = rgb if isinstance(rgb, Image.Image) else Image.fromarray(rgb)
        x = self.tf(img.convert("RGB")).unsqueeze(0).to(self.device)
        return float(self.model(x).float().cpu()[0, 0])
