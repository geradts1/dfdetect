from __future__ import annotations

import hashlib
import os
from functools import lru_cache

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WEIGHTS_DIR = os.environ.get("DFDETECT_WEIGHTS", os.path.join(ROOT, "weights"))


def pick_device(device: str | None = None) -> str:
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=64)
def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class Detector:
    """Minimal interface. Subclasses set name/modality and implement load()."""

    name: str = "base"
    modality: str = "image"  # image | face | audio
    paper: str = ""
    licence: str = ""

    def __init__(self, device: str | None = None):
        self.device = pick_device(device)
        self._loaded = False

    def load(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()
            self._loaded = True

    def provenance(self) -> dict:
        """Model identity for the case file (chain of custody)."""
        return {
            "name": self.name,
            "modality": self.modality,
            "paper": self.paper,
            "licence": self.licence,
            "weights": getattr(self, "weights_path", None),
            "weights_sha256": getattr(self, "weights_sha256", None),
        }
