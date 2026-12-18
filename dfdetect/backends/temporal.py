"""Temporal detectors for (fully) AI-generated video.

1. CaDet (Sun, Li, Mei, Shou - "VAE Rhythm", arXiv:2611.21114, Nov 2026)
   Frozen DINOv3 ViT-L/16 with two paths: an artifact path trained on
   real-vs-VAE-reconstruction pairs and a semantic path. Score = sum of
   z-scores w.r.t. real validation videos (0 = typical real video). Best
   AUROC on AIGVDBench, DF26 and three 2026 closed-source generators.

2. VAE Rhythm phase scan (same paper), zero-shot: re-encodes the clip with
   the Wan2.1 causal VAE from 24 start offsets and measures the PERIODICITY
   of the reconstruction error. Generated video carries a period-4/8 rhythm
   of the generator's temporal VAE; camera video does not. Expensive
   (GPU strongly advised) -> off by default, switch on with rhythm=True.

3. ReStraV (Interno et al., NeurIPS 2025): geometry of the DINOv2 feature
   trajectory over 24 frames / 2 s (step distance and curvature). Natural
   video traces straighter paths. No released classifier -> we expose the
   descriptor statistics as features; the per-modality logistic fuser in
   `dfdetect calibrate` learns their weights on YOUR reference data.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .base import Detector


class CaDetDetector(Detector):
    name = "cadet_seed0"
    modality = "video"
    paper = "Sun et al., VAE Rhythm: Temporal Decoding Traces for AI-Generated Video Detection, arXiv:2611.21114 (2026)"
    licence = "MIT (vae-rhythm); DINOv3 licence (Meta) for the backbone"

    def __init__(self, device=None, repo_id="Jack97/CaDet", seed="seed0"):
        super().__init__(device)
        self.repo_id, self.seed = repo_id, seed
        self.name = f"cadet_{seed}"

    def load(self):
        from huggingface_hub import snapshot_download
        from vae_rhythm.cadet.detector import CaDet

        path = snapshot_download(self.repo_id)
        self.weights_path = f"hf://{self.repo_id}/{self.seed}@{os.path.basename(path)} + timm vit_large_patch16_dinov3.lvd1689m"
        self.model = CaDet(os.path.join(path, self.seed), device=self.device)

    def score_video(self, path: str) -> dict:
        self.ensure_loaded()
        r = self.model.score_video(path)
        return {k: float(v) for k, v in r.items()}


class VAERhythmScanner(Detector):
    name = "vae_rhythm_wan21"
    modality = "video"
    paper = CaDetDetector.paper
    licence = "see github.com/showlab/vae-rhythm; Wan2.1 VAE Apache-2.0"

    def __init__(self, device=None, short_side_cap: int = 720):
        super().__init__(device)
        self.cap = short_side_cap

    def load(self):
        from vae_rhythm.vaes import VAE

        dtype = "bf16" if self.device.startswith("cuda") else "fp32"
        self.vae = VAE("wan21", device=self.device, dtype=dtype)
        self.weights_path = "hf://Wan-AI/Wan2.1-T2V-1.3B-Diffusers/vae"

    def score_video(self, path: str) -> dict:
        self.ensure_loaded()
        from vae_rhythm.scan import scan_video

        r = scan_video(path, vae=self.vae, short_side_cap=self.cap, device=self.device)
        out = {"ppk": float(r.ppk), "C4": float(r.stats.get("C4", np.nan)), "C8": float(r.stats.get("C8", np.nan))}
        if getattr(r, "z_ppk", None) is not None:
            out["z_ppk"] = float(r.z_ppk)
        return out


class ReStraVFeatures(Detector):
    name = "restrav_dinov2s"
    modality = "video"
    paper = "Interno et al., AI-Generated Video Detection via Perceptual Straightening, NeurIPS 2025"
    licence = "method; DINOv2 Apache-2.0"

    def __init__(self, device=None, T: int = 24, window_s: float = 2.0):
        super().__init__(device)
        self.T, self.window = T, window_s

    def load(self):
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained("facebook/dinov2-small").to(self.device).eval()
        self.weights_path = "hf://facebook/dinov2-small"
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    @staticmethod
    def clip(path: str, T: int, window_s: float) -> np.ndarray:
        """T frames evenly spaced over window_s seconds centred on the video (as in ReStraV)."""
        import av

        with av.open(path) as c:
            vs = c.streams.video[0]
            dur = float(vs.duration * vs.time_base) if vs.duration else c.duration / 1e6
            centre = dur / 2
            want = np.clip(centre - window_s / 2 + np.arange(T) * window_s / (T - 1), 0, max(dur - 1e-3, 0))
            frames, ts = [], []
            c.seek(int(max(want[0] - 1, 0) / vs.time_base), stream=vs)
            for fr in c.decode(video=0):
                if fr.time is None:
                    continue
                frames.append(fr)
                ts.append(fr.time)
                if fr.time >= want[-1]:
                    break
        ts = np.asarray(ts)
        idx = [int(np.argmin(np.abs(ts - w))) for w in want]  # "repeat_last" if video shorter
        return np.stack([frames[i].to_ndarray(format="rgb24") for i in idx])

    @torch.no_grad()
    def features(self, path: str) -> dict:
        self.ensure_loaded()
        fr = torch.from_numpy(self.clip(path, self.T, self.window)).permute(0, 3, 1, 2).float() / 255.0
        fr = torch.nn.functional.interpolate(fr, size=(224, 224), mode="bicubic", antialias=True, align_corners=False)
        x = ((fr - self.mean) / self.std).to(self.device)
        Z = self.model(pixel_values=x).last_hidden_state.flatten(1).float().cpu()  # CLS + patch tokens, layer-normed
        dZ = Z[1:] - Z[:-1]
        d = dZ.norm(dim=-1)
        cos = torch.nn.functional.cosine_similarity(dZ[:-1], dZ[1:], dim=-1)
        theta = torch.rad2deg(torch.acos(cos.clamp(-1, 1)))
        # scale-free distance (relative to mean token norm) so resolution / content energy matter less
        dn = d / Z.norm(dim=-1).mean()
        return {
            "theta_mean": float(theta.mean()), "theta_var": float(theta.var(unbiased=False)),
            "theta_max": float(theta.max()), "dist_mean": float(dn.mean()),
            "dist_cv": float(d.std() / (d.mean() + 1e-9)),
            "descriptor21": torch.cat([d[:7], theta[:6], torch.stack([d.mean(), d.min(), d.max(), d.var(unbiased=False),
                                                                       theta.mean(), theta.min(), theta.max(), theta.var(unbiased=False)])]).tolist(),
        }
