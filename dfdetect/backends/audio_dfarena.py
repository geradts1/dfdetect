"""DF Arena 500M (RAPTOR; Kulkarni et al. 2026) - speech deepfake / spoof detector.

XLS-R 300M front-end, attention pooling over all transformer layers,
4-block Conformer back-end. Trained on a broad mix (classic TTS/VC, singing,
codec, multilingual). Reported mean EER 5.09% over 24 public datasets on the
Speech Anti-Spoofing Arena; ASVspoof 5 is the hardest at 13.4% EER.

The original wrapper only looks at the first ~4.04 s. For forensic use we
score the WHOLE recording with overlapping 4.04 s windows and keep the
timeline, so a short spliced segment in a long call is not missed.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from .base import Detector, file_sha256

WIN = 64600  # samples @ 16 kHz, model's training window
SR = 16000


def _pad(x: np.ndarray) -> np.ndarray:
    if len(x) >= WIN:
        return x[:WIN]
    return np.tile(x, WIN // max(len(x), 1) + 1)[:WIN]


def load_delta(folder: str) -> dict:
    """Fine-tuned weights stored as a float16 difference set (only changed tensors), split into
    parts (manifest.json + delta.part000 ...). Checks the SHA-256 in the manifest; returns float32 tensors."""
    import hashlib
    import io

    man = json.load(open(os.path.join(folder, "manifest.json")))
    blob = b"".join(open(os.path.join(folder, f"delta.part{i:03d}"), "rb").read() for i in range(man["n_parts"]))
    got = hashlib.sha256(blob).hexdigest()
    if got != man["delta_sha256"]:
        raise ValueError(f"delta checksum mismatch in {folder}: {got} != {man['delta_sha256']}")
    d = torch.load(io.BytesIO(blob), map_location="cpu")
    return {k: (v.float() if v.is_floating_point() else v) for k, v in d.items()}


class DFArenaDetector(Detector):
    name = "df_arena_500m"
    modality = "audio"
    paper = "Kulkarni et al., Do Compact SSL Backbones Matter for Audio Deepfake Detection? (RAPTOR), arXiv:2603.06164"
    licence = "see HF model card (other)"

    def __init__(self, device=None, repo_id="SpeechAntiSpoofingBenchmarks/DF_Arena_500M_V_1", hop_s: float = 2.0, batch: int = 8, weights: str | None = None):
        super().__init__(device)
        self.repo_id, self.hop, self.batch, self.override = repo_id, int(hop_s * SR), batch, weights

    def _is_delta(self):
        return bool(self.override) and os.path.isdir(self.override)

    def load(self):
        import importlib.util

        from huggingface_hub import snapshot_download

        path = snapshot_download(self.repo_id)
        # network definition is loaded from the official HF snapshot (licence "other": not redistributed here)
        spec = importlib.util.spec_from_file_location("df_arena_net", os.path.join(path, "_net.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        DFArenaNet = mod.DFArenaNet
        base_path = os.path.join(path, "pytorch_model.bin")
        self.weights_path = self.override or base_path
        if self.override:
            self.name = "df_arena_500m_ft"
        net = DFArenaNet("facebook/wav2vec2-xls-r-300m", 1024)
        sd = torch.load(base_path if self._is_delta() else self.weights_path, map_location="cpu")
        sd = sd.get("state_dict", sd)
        if self._is_delta():
            sd.update(load_delta(self.override))
            self.weights_sha256 = json.load(open(os.path.join(self.override, "manifest.json")))["delta_sha256"]
        else:
            self.weights_sha256 = file_sha256(self.weights_path)
        net.load_state_dict(sd, strict=True)
        self.net = net.to(self.device).eval()

    @torch.no_grad()
    def score_audio(self, wav16k: np.ndarray) -> dict:
        """wav16k: mono float32 at 16 kHz. Returns per-window logits (higher = fake)."""
        self.ensure_loaded()
        x = np.asarray(wav16k, dtype=np.float32).reshape(-1)
        if len(x) <= WIN:
            starts = [0]
        else:
            starts = list(range(0, len(x) - WIN + 1, self.hop))
            if starts[-1] + WIN < len(x):
                starts.append(len(x) - WIN)
        segs = [_pad(x[s:s + WIN]) for s in starts]
        logits = []
        for i in range(0, len(segs), self.batch):
            xt = torch.from_numpy(np.stack(segs[i:i + self.batch])).to(self.device)
            out = self.net(xt).reshape(-1, 2).float().cpu()  # index 0 = spoof, 1 = bona fide
            logits += (out[:, 0] - out[:, 1]).tolist()
        return {
            "t_start_s": [s / SR for s in starts],
            "t_end_s": [min(s + WIN, len(x)) / SR for s in starts],
            "logit": logits,
        }
