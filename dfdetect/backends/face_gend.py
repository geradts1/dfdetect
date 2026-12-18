"""GenD (Yermakov, Cech, Matas, Fritz, WACV 2026) - face-manipulation detector.

Foundation encoder (CLIP ViT-L/14, Perception Encoder or DINOv2) of which only
the LayerNorm parameters are tuned, with L2-normalised features on a
hypersphere + metric learning. Best average cross-dataset AUROC over 14 face
deepfake video benchmarks (2019-2025). Covers face swap, reenactment and
lip-sync on aligned face crops.

Face detection/alignment follows the authors' pipeline exactly (InsightFace
RetinaFace det_10g, 5-point affine alignment, scale 1.3, 256x256) because the
detector is sensitive to crop geometry.

Licence: MIT.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import torch
from PIL import Image

from .base import WEIGHTS_DIR, Detector

_DST = np.array([[0.34, 0.46], [0.66, 0.46], [0.5, 0.64], [0.37, 0.82], [0.63, 0.82]], dtype=np.float32)


def align_face(img: np.ndarray, landmarks: np.ndarray, size=(256, 256), scale: float = 1.3) -> np.ndarray:
    """Verbatim geometry of GenD's detector.py::align_face."""
    dst = _DST.copy()
    dst[:, 0] *= size[0]
    dst[:, 1] *= size[1]
    mx, my = size[0] * (scale - 1) / 2.0, size[1] * (scale - 1) / 2.0
    dst[:, 0] += mx
    dst[:, 1] += my
    dst[:, 0] *= size[0] / (size[0] + 2 * mx)
    dst[:, 1] *= size[1] / (size[1] + 2 * my)
    M = cv2.estimateAffinePartial2D(landmarks.astype(np.float32), dst, method=cv2.LMEDS)[0]
    return cv2.warpAffine(img, M, size, flags=cv2.INTER_LINEAR)


class FaceFinder:
    def __init__(self, weights_dir=WEIGHTS_DIR, det_thresh=0.4):
        from third_party.gend_hf.retinaface import RetinaFace

        path = os.path.join(weights_dir, "buffalo_l", "det_10g.onnx")
        prov = ["CPUExecutionProvider"]
        if torch.cuda.is_available():
            prov = ["CUDAExecutionProvider"] + prov
        self.model = RetinaFace(path, providers=prov)
        self.model.prepare(ctx_id=0, nms_thresh=0.4, input_size=(640, 640), det_thresh=det_thresh)

    def faces(self, rgb: np.ndarray, min_size: int = 48, max_faces: int = 4):
        """Return list of (bbox, score, aligned_rgb_256) - largest faces first."""
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        det, kps = self.model.detect(bgr)
        out = []
        if det is None or len(det) == 0:
            return out
        areas = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
        for i in np.argsort(-areas)[:max_faces]:
            w, h = det[i, 2] - det[i, 0], det[i, 3] - det[i, 1]
            if min(w, h) < min_size:
                continue
            crop_bgr = align_face(bgr, kps[i])
            out.append((det[i, :4].tolist(), float(det[i, 4]), cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)))
        return out


class GenDDetector(Detector):
    modality = "face"
    paper = "Yermakov et al., Deepfake Detection that Generalizes Across Benchmarks, WACV 2026"
    licence = "MIT"

    def __init__(self, device=None, repo_id="yermandy/GenD_CLIP_L_14"):
        super().__init__(device)
        self.repo_id = repo_id
        self.name = "gend_" + os.path.basename(repo_id.rstrip("/")).replace("GenD_", "").lower()

    def load(self):
        from huggingface_hub import snapshot_download

        from third_party.gend_hf.modeling_gend import GenD

        path = self.repo_id if os.path.isdir(self.repo_id) else snapshot_download(self.repo_id)
        self.weights_path = f"hf://{self.repo_id}@{os.path.basename(path)}"
        self.weights_sha256 = None  # HF revision hash pins the weights
        self.model = GenD.from_pretrained(path).to(self.device).eval()
        self.fake_index = 1  # verified on FF++ samples in tests/test_smoke.py

    @torch.no_grad()
    def score_faces(self, faces_rgb: list[np.ndarray]) -> list[float]:
        if not faces_rgb:
            return []
        self.ensure_loaded()
        x = torch.stack([self.model.feature_extractor.preprocess(Image.fromarray(f)) for f in faces_rgb])
        logits = self.model(x.to(self.device)).float().cpu()
        k = self.fake_index
        return (logits[:, k] - logits[:, 1 - k]).tolist()
