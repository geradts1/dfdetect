"""Media I/O: type sniffing, frame sampling, audio extraction. Never re-encodes
images before analysis (re-encoding would alter the traces being measured)."""
from __future__ import annotations

import mimetypes
import os
import subprocess

import numpy as np
from PIL import Image, ImageOps

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".avif"}
AUD_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma", ".amr"}
VID_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".3gp", ".ts", ".mts"}


def media_type(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in IMG_EXT:
        return "image"
    if ext in AUD_EXT:
        return "audio"
    if ext in VID_EXT:
        return "video"
    mt = (mimetypes.guess_type(path)[0] or "").split("/")[0]
    if mt in ("image", "audio", "video"):
        return mt
    raise ValueError(f"Unknown media type: {path}")


def load_image(path: str) -> np.ndarray:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)  # orientation only, no resampling of pixel content
    return np.asarray(im.convert("RGB"))


def image_metadata(path: str) -> dict:
    im = Image.open(path)
    md = {"format": im.format, "size": im.size, "mode": im.mode}
    try:
        exif = im.getexif()
        md["exif_tags"] = len(exif)
        sw = exif.get(305)
        if sw:
            md["software"] = str(sw)
    except Exception:
        pass
    if im.format == "JPEG":
        q = getattr(im, "quantization", None)
        if q:
            md["jpeg_qtables"] = len(q)
    # C2PA / content credentials are reported, never trusted blindly
    with open(path, "rb") as f:
        head = f.read(2_000_000)
    md["c2pa_manifest_present"] = b"c2pa" in head or b"jumb" in head
    return md


def _ffmpeg() -> str:
    if os.environ.get("DFDETECT_FFMPEG"):  # e.g. system ffmpeg with AMR/GSM support on Colab
        return os.environ["DFDETECT_FFMPEG"]
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    """Decode any audio/video container to mono float32 at sr via ffmpeg."""
    cmd = [_ffmpeg(), "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=False).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def video_frames(path: str, n: int = 32) -> tuple[list[np.ndarray], list[float], dict]:
    """Uniformly sample n decoded frames (RGB) with their timestamps."""
    import av

    with av.open(path) as c:
        vs = c.streams.video[0]
        info = {
            "codec": vs.codec_context.name,
            "width": vs.codec_context.width,
            "height": vs.codec_context.height,
            "fps": float(vs.average_rate) if vs.average_rate else None,
            "duration_s": float(vs.duration * vs.time_base) if vs.duration else (c.duration / 1e6 if c.duration else None),
            "frames": vs.frames or None,
            "has_audio": len(c.streams.audio) > 0,
        }
    total = info["frames"]
    with av.open(path) as c:
        frames, ts = [], []
        if not total:  # count once if container does not tell us
            total = sum(1 for _ in c.decode(video=0))
            c.seek(0)
        want = set(np.unique(np.linspace(0, total - 1, min(n, total)).round().astype(int)).tolist())
        for i, fr in enumerate(c.decode(video=0)):
            if i in want:
                frames.append(fr.to_ndarray(format="rgb24"))
                ts.append(float(fr.time) if fr.time is not None else i / (info["fps"] or 25))
            if i >= max(want):
                break
    info["frames"] = total
    return frames, ts, info
